use candle_core::{Device, Error};

fn without_backtrace(mut error: Error) -> Error {
    while let Error::WithBacktrace { inner, .. } = error {
        error = *inner;
    }
    error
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
    use candle_core::{DType, DeviceLocation, Tensor};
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
            without_backtrace(input.add(&input).unwrap_err()),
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
    Ok(())
}
