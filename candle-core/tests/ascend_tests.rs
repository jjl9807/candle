use candle_core::{DType, Device, Error, Layout, Result, Tensor};

fn without_backtrace(mut error: Error) -> Error {
    while let Error::WithBacktrace { inner, .. } = error {
        error = *inner;
    }
    error
}

fn check_addition(device: &Device) -> Result<()> {
    // All inputs and sums are exactly representable in f32.
    let check = |sum: Tensor, dims: &[usize], expected: &[f32]| -> Result<()> {
        assert!(sum.device().same_device(device));
        assert_eq!(sum.dtype(), DType::F32);
        assert_eq!(sum.layout(), &Layout::contiguous(dims));
        assert_eq!(sum.flatten_all()?.to_vec1::<f32>()?, expected);
        Ok(())
    };

    let values = [-1.5f32, 0., 2.25, 3.5, -4., 5.];
    let padded = [9f32, 10., 11., 0.5, -5., -1.25, -3.5, -1., -2.];
    let x = Tensor::from_slice(&values, (2, 3), device)?;
    let y = Tensor::from_slice(&padded, (3, 3), device)?;
    let rows = y.narrow(0, 1, 2)?;
    assert_eq!(rows.layout().start_offset(), 3);
    check(x.add(&x)?, &[2, 3], &[-3., 0., 4.5, 7., -8., 10.])?;
    check(rows.add(&x)?, &[2, 3], &[-1., -5., 1., 0., -5., 3.])?;
    check(
        x.t()?.add(&rows.t()?)?,
        &[3, 2],
        &[-1., 0., -5., -5., 1., 3.],
    )?;

    let bias = rows.get(0)?;
    assert!(matches!(
        without_backtrace(x.add(&bias).unwrap_err()),
        Error::ShapeMismatchBinaryOp { op: "add", .. }
    ));
    check(
        x.broadcast_add(&bias)?,
        &[2, 3],
        &[-1., -5., 1., 4., -9., 3.75],
    )?;
    let expanded = bias.broadcast_as((2, 3))?;
    assert_eq!(expanded.stride(), [0, 1]);
    check(
        expanded.add(&expanded)?,
        &[2, 3],
        &[1., -10., -2.5, 1., -10., -2.5],
    )?;
    let column = x.narrow(1, 1, 1)?;
    check(
        column.broadcast_add(&bias)?,
        &[2, 3],
        &[0.5, -5., -1.25, -3.5, -9., -5.25],
    )?;

    let scalar = Tensor::new(0.5f32, device)?;
    check(scalar.add(&scalar)?, &[], &[1.])?;
    check(
        scalar.broadcast_add(&x)?,
        &[2, 3],
        &[-1., 0.5, 2.75, 4., -3.5, 5.5],
    )?;
    let empty = Tensor::zeros((0, 3), DType::F32, device)?;
    check(empty.add(&empty)?, &[0, 3], &[])?;
    check(empty.broadcast_add(&bias)?, &[0, 3], &[])?;

    assert_eq!(x.flatten_all()?.to_vec1::<f32>()?, values);
    assert_eq!(y.flatten_all()?.to_vec1::<f32>()?, padded);
    assert_eq!(scalar.to_scalar::<f32>()?, 0.5);
    Ok(())
}

#[test]
fn addition_cpu_reference() -> Result<()> {
    check_addition(&Device::Cpu)
}

fn check_matmul(device: &Device) -> Result<()> {
    let inputs = [9f32, 8., 7., 1., 2., -1., 0., -1., 2.];
    let weights = [
        6f32, 5., 4., 1., 0., 0., 0., 1., 0., 0., 0., 1., 1., -1., 1.,
    ];
    let padded_x = Tensor::from_slice(&inputs, (3, 3), device)?;
    let padded_w = Tensor::from_slice(&weights, (5, 3), device)?;
    let x = padded_x.narrow(0, 1, 2)?;
    let w = padded_w.narrow(0, 1, 4)?.t()?;
    assert_eq!(x.layout().start_offset(), 3);
    assert_eq!(w.layout().start_offset(), 3);
    assert_eq!(w.stride(), [1, 3]);

    let product = x.matmul(&w)?;
    assert!(product.device().same_device(device));
    assert_eq!(product.dtype(), DType::F32);
    assert_eq!(product.layout(), &Layout::contiguous((2, 4)));
    assert_eq!(
        product.to_vec2::<f32>()?,
        [[1., 2., -1., -2.], [0., -1., 2., 3.]]
    );
    product.zero_set()?;
    assert_eq!(padded_x.flatten_all()?.to_vec1::<f32>()?, inputs);
    assert_eq!(padded_w.flatten_all()?.to_vec1::<f32>()?, weights);

    let rhs = Tensor::new(&[[1f32, 2.], [-1., 1.], [0., 1.]], device)?;
    assert_eq!(x.matmul(&rhs)?.to_vec2::<f32>()?, [[-1., 3.], [1., 1.]]);
    let empty = Tensor::zeros((2, 0), DType::F32, device)?;
    let zeros = empty.matmul(&Tensor::zeros((0, 3), DType::F32, device)?)?;
    assert!(zeros.device().same_device(device));
    assert_eq!(zeros.to_vec2::<f32>()?, [[0.; 3]; 2]);
    let no_rows = Tensor::zeros((0, 3), DType::F32, device)?.matmul(&rhs)?;
    assert_eq!(no_rows.dims(), [0, 2]);
    assert!(no_rows.flatten_all()?.to_vec1::<f32>()?.is_empty());
    assert!(matches!(
        without_backtrace(x.matmul(&x).unwrap_err()),
        Error::ShapeMismatchBinaryOp { op: "matmul", .. }
    ));
    if device.is_ascend() {
        // A batch of one is still a rank-three operation.
        assert!(matches!(
            without_backtrace(x.unsqueeze(0)?.matmul(&rhs.unsqueeze(0)?).unwrap_err()),
            Error::UnsupportedAscendOp(_)
        ));
    }
    Ok(())
}

fn check_relu(device: &Device) -> Result<()> {
    let values = [
        9f32,
        8.,
        7.,
        6.,
        -3.5,
        -0.,
        0.,
        1.5,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NAN,
        -0.25,
    ];
    let input = Tensor::from_slice(&values, (3, 4), device)?;
    let view = input.narrow(0, 1, 2)?.t()?;
    let output = view.relu()?;
    assert!(output.device().same_device(device));
    assert_eq!(output.dtype(), DType::F32);
    assert_eq!(output.layout(), &Layout::contiguous((4, 2)));
    // Candle's f32 ReLU uses max(x, 0), so a NaN input produces zero.
    assert_eq!(
        output.to_vec2::<f32>()?,
        [[0., 0.], [0., f32::INFINITY], [0., 0.], [1.5, 0.]]
    );
    output.zero_set()?;
    let original = input.flatten_all()?.to_vec1::<f32>()?;
    for (actual, expected) in original.iter().zip(values) {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
    assert_eq!(input.get(1)?.get(0)?.relu()?.to_scalar::<f32>()?, 0.);
    let empty = Tensor::zeros((0, 4), DType::F32, device)?.relu()?;
    assert!(empty.device().same_device(device));
    assert_eq!(empty.dims(), [0, 4]);
    assert!(empty.flatten_all()?.to_vec1::<f32>()?.is_empty());
    Ok(())
}

#[test]
fn matmul_cpu_reference() -> Result<()> {
    check_matmul(&Device::Cpu)
}

#[test]
fn relu_cpu_reference() -> Result<()> {
    check_relu(&Device::Cpu)
}

#[cfg(not(feature = "ascend"))]
#[test]
fn ascend_disabled() {
    assert!(!Device::Cpu.is_ascend());
    assert!(matches!(
        without_backtrace(Device::new_ascend(0).unwrap_err()),
        Error::NotCompiledWithAscendSupport
    ));
}

#[cfg(feature = "ascend")]
#[test]
#[ignore = "requires CANN and an accessible Ascend device"]
fn ascend_device_and_storage() -> anyhow::Result<()> {
    use candle_core::quantized::{GgmlDType, QTensor};
    use candle_core::DeviceLocation;
    use safetensors::tensor::View;

    let ordinal = match std::env::var("CANDLE_CANN_DEVICE") {
        Ok(value) => value.parse::<usize>()?,
        Err(std::env::VarError::NotPresent) => 0,
        Err(err) => return Err(err.into()),
    };
    let data = [-1.5f32, 0., 1.25, 2., 3., 4., 5., 6., 7.];
    let tensor = {
        let device = Device::new_ascend(ordinal)?;
        assert!(device.is_ascend());
        assert_eq!(device.backend_name(), "ascend");
        assert!(!device.supports_bf16());
        assert_eq!(
            device.location(),
            DeviceLocation::Ascend { npu_id: ordinal }
        );
        assert!(device.same_device(&Device::new_ascend(ordinal)?));
        assert!(matches!(
            without_backtrace(Device::new_ascend(ordinal + 1).unwrap_err()),
            Error::Ascend(candle_cann::Error::DeviceInUse { .. })
        ));

        let cpu = Tensor::from_slice(&data, (3, 3), &Device::Cpu)?;
        for input in [
            Tensor::from_slice(&data, (3, 3), &device)?,
            Tensor::from_vec(data.to_vec(), (3, 3), &device)?,
            cpu.to_device(&device)?,
        ] {
            assert!(input.device().same_device(&device));
            assert_eq!(input.dtype(), DType::F32);
            assert_eq!(input.to_vec2::<f32>()?, cpu.to_vec2::<f32>()?);
            assert_eq!(input.get(1)?.get(1)?.to_scalar::<f32>()?, data[4]);
        }

        let rows = cpu.narrow(0, 1, 2)?;
        for view in [rows.clone(), rows.t()?, rows.get(0)?.broadcast_as((2, 3))?] {
            let expected = view.to_vec2::<f32>()?;
            let input = view.to_device(&device)?;
            assert_eq!(input.layout(), view.layout());
            assert_eq!(input.to_vec2::<f32>()?, expected);
            assert!(format!("{input}").contains(&format!("ascend:{ordinal}")));
            assert_eq!(View::data(&input), View::data(&view));
            let copy = input.copy()?;
            assert_ne!(copy.id(), input.id());
            assert!(copy.device().same_device(&device));
            assert_eq!(copy.layout(), view.layout());
            let output = copy.to_device(&Device::Cpu)?;
            assert!(output.device().is_cpu());
            assert_eq!(output.layout(), view.layout());
            assert_eq!(output.to_vec2::<f32>()?, expected);
        }

        for empty in [
            Tensor::from_vec(Vec::<f32>::new(), 0, &device)?,
            Tensor::zeros(0, DType::F32, &device)?,
        ] {
            empty.zero_set()?;
            let output = empty.copy()?.to_device(&Device::Cpu)?;
            assert!(output.to_vec1::<f32>()?.is_empty());
        }
        assert!(matches!(
            without_backtrace(Tensor::zeros(1, DType::U32, &device).unwrap_err()),
            Error::UnsupportedDTypeForOp(DType::U32, _)
        ));
        assert!(Tensor::new(1u32, &device).is_err());
        let input = Tensor::from_slice(&data, data.len(), &device)?;
        let copy = input.copy()?;
        copy.narrow(0, 3, 3)?.zero_set()?;
        assert_eq!(
            copy.to_vec1::<f32>()?,
            [-1.5, 0., 1.25, 0., 0., 0., 5., 6., 7.]
        );
        assert_eq!(input.to_vec1::<f32>()?, data);
        assert!(matches!(
            without_backtrace(copy.reshape((3, 3))?.t()?.zero_set().unwrap_err()),
            Error::RequiresContiguous { .. }
        ));
        assert!(matches!(
            without_backtrace(QTensor::quantize(&input, GgmlDType::F32).unwrap_err()),
            Error::UnsupportedAscendOp(_)
        ));
        assert!(matches!(
            without_backtrace(input.add(&cpu.flatten_all()?).unwrap_err()),
            Error::DeviceMismatchBinaryOp { .. }
        ));
        assert!(matches!(
            without_backtrace(input.mul(&input).unwrap_err()),
            Error::UnsupportedAscendOp(_)
        ));
        assert!(matches!(
            without_backtrace(input.sqrt().unwrap_err()),
            Error::UnsupportedAscendOp(_)
        ));
        input
    };

    std::thread::scope(|scope| -> candle_core::Result<()> {
        let reader = scope.spawn(|| tensor.to_vec1::<f32>());
        let device = Device::new_ascend(ordinal)?;
        assert!(tensor.device().same_device(&device));
        assert_eq!(tensor.copy()?.to_vec1::<f32>()?, data);
        assert_eq!(reader.join().expect("Ascend reader panicked")?, data);
        Ok(())
    })?;

    // The tensor holds the last device handle and releases it from a different thread.
    std::thread::spawn(move || -> candle_core::Result<()> {
        assert_eq!(tensor.copy()?.to_vec1::<f32>()?, data);
        tensor.device().synchronize()
    })
    .join()
    .expect("Ascend worker panicked")?;

    assert!(matches!(
        without_backtrace(Device::new_ascend(u32::MAX as usize).unwrap_err()),
        Error::Ascend(candle_cann::Error::InvalidDevice { .. })
    ));
    let device = Device::new_ascend(ordinal)?;
    let zeros = Tensor::zeros((2, 3), DType::F32, &device)?;
    assert_eq!(zeros.to_vec2::<f32>()?, [[0.; 3]; 2]);
    check_addition(&device)?;
    check_matmul(&device)?;
    check_relu(&device)?;
    Ok(())
}
