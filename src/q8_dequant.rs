//! CPU-side GGUF dequantization helpers.
//!
//! Kokoro and the GPU Moonshine backends read quantized tensors on the CPU
//! before moving them to their target device. Q8_0 is handled directly here;
//! other formats use Candle's dequantizer.

use candle_core::quantized::{GgmlDType, GgmlType, QTensor, k_quants::BlockQ8_0};
use candle_core::{Device, Result, Tensor};

#[cfg(feature = "fast-cpu")]
use rayon::prelude::*;

fn q8_0_values(qtensor: &QTensor) -> Result<Vec<f32>> {
    let elem_count = qtensor.shape().elem_count();
    if !elem_count.is_multiple_of(BlockQ8_0::BLCK_SIZE) {
        candle_core::bail!(
            "Q8_0 tensor has {elem_count} elements, which is not divisible by {}",
            BlockQ8_0::BLCK_SIZE
        );
    }

    let data = qtensor.data()?;
    let block_bytes = std::mem::size_of::<BlockQ8_0>();
    let block_count = elem_count / BlockQ8_0::BLCK_SIZE;
    let expected_bytes = block_count * block_bytes;
    if data.len() != expected_bytes {
        candle_core::bail!(
            "Q8_0 tensor has {} bytes of data, expected {expected_bytes}",
            data.len()
        );
    }
    if data.as_ptr() as usize % std::mem::align_of::<BlockQ8_0>() != 0 {
        candle_core::bail!("Q8_0 tensor data is not suitably aligned");
    }

    // QTensor's CPU storage is an aligned allocation of GGML blocks. The size
    // and alignment checks above make viewing its bytes as blocks safe.
    let blocks =
        unsafe { std::slice::from_raw_parts(data.as_ptr() as *const BlockQ8_0, block_count) };
    let mut values = vec![0f32; elem_count];

    #[cfg(feature = "fast-cpu")]
    const BLOCKS_PER_CHUNK: usize = 4096;

    #[cfg(feature = "fast-cpu")]
    blocks
        .par_chunks(BLOCKS_PER_CHUNK)
        .zip(values.par_chunks_mut(BLOCKS_PER_CHUNK * BlockQ8_0::BLCK_SIZE))
        .for_each(|(src, dst)| BlockQ8_0::to_float(src, dst));

    #[cfg(not(feature = "fast-cpu"))]
    BlockQ8_0::to_float(blocks, &mut values);

    Ok(values)
}

/// Dequantize a CPU GGUF tensor to F32 on `device`.
pub fn dequantize(qtensor: &QTensor, device: &Device) -> Result<Tensor> {
    if qtensor.dtype() == GgmlDType::Q8_0 && qtensor.device().is_cpu() {
        let values = q8_0_values(qtensor)?;
        Tensor::from_vec(values, qtensor.shape().clone(), device)
    } else {
        qtensor.dequantize(device)
    }
}

/// Dequantize an `[out, input]` matrix and return its transpose flattened in
/// row-major order (`[input, out]`), as required by the GPU matmul backends.
pub fn dequant_2d(shape: (usize, usize), qtensor: &QTensor) -> anyhow::Result<Vec<f32>> {
    let actual = qtensor.shape().dims2()?;
    if actual != shape {
        anyhow::bail!("expected a {shape:?} weight matrix, got {actual:?}");
    }

    let tensor = dequantize(qtensor, &Device::Cpu)?;
    Ok(tensor.t()?.contiguous()?.flatten_all()?.to_vec1::<f32>()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_0_matches_candle() -> Result<()> {
        let values: Vec<f32> = (0..64).map(|i| i as f32 / 10.0 - 3.2).collect();
        let source = Tensor::from_vec(values, (2, 32), &Device::Cpu)?;
        let quantized = QTensor::quantize(&source, GgmlDType::Q8_0)?;

        let actual = dequantize(&quantized, &Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let expected = quantized
            .dequantize(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn dequant_2d_transposes() -> anyhow::Result<()> {
        let values: Vec<f32> = (0..64).map(|i| i as f32 / 10.0 - 3.2).collect();
        let source = Tensor::from_vec(values, (2, 32), &Device::Cpu)?;
        let quantized = QTensor::quantize(&source, GgmlDType::Q8_0)?;

        let actual = dequant_2d((2, 32), &quantized)?;
        let expected = quantized
            .dequantize(&Device::Cpu)?
            .t()?
            .contiguous()?
            .flatten_all()?
            .to_vec1::<f32>()?;

        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn non_q8_formats_use_candle_fallback() -> Result<()> {
        let source = Tensor::from_vec(vec![1f32, 2., 3., 4.], (2, 2), &Device::Cpu)?;
        let quantized = QTensor::quantize(&source, GgmlDType::F32)?;

        let actual = dequantize(&quantized, &Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(actual, vec![1., 2., 3., 4.]);
        Ok(())
    }
}
