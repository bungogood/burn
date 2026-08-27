use super::*;
use burn_fusion::inspect::FusionInspector;
use burn_tensor::{Device, TensorData, Tolerance, activation::relu, module::group_norm};

fn assert_group_norm_epilogue_fused(inspector: FusionInspector) {
    let reports = inspector.drain();
    assert!(
        reports
            .iter()
            .flat_map(|report| report.fused_blocks())
            .any(|block| block.fuser_name() == Some("GroupNormEpilogue")),
        "expected GroupNormEpilogue fusion, got {reports:#?}"
    );
}

#[test]
fn group_norm_relu_fuses_without_public_epilogue_api() {
    let stream = test_stream();
    stream.executes(|| {
        let device: Device = Default::default();
        let input = TestTensor::<3>::from([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]]);
        let gamma = TestTensor::<1>::ones([4], &device);
        device.sync().unwrap();

        let inspector = FusionInspector::install(stream);
        let output = relu(group_norm(input, Some(gamma), None, 2, 0.0));
        let actual = output.into_data();
        device.sync().unwrap();

        let expected = TensorData::from([[
            [0.0, 0.0],
            [0.4472136, 1.3416408],
            [0.0, 0.0],
            [0.4472136, 1.3416408],
        ]]);
        actual.assert_approx_eq::<FloatElem>(
            &expected,
            Tolerance::relative(1e-5).set_half_precision_relative(5e-3),
        );
        assert_group_norm_epilogue_fused(inspector);
    });
}

#[test]
fn group_norm_add_relu_fuses_without_public_epilogue_api() {
    let stream = test_stream();
    stream.executes(|| {
        let device: Device = Default::default();
        let input = TestTensor::<3>::from([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]]);
        let residual = TestTensor::<3>::ones([1, 2, 4], &device).swap_dims(1, 2);
        device.sync().unwrap();

        let inspector = FusionInspector::install(stream);
        let output = relu(group_norm(input, None, None, 2, 0.0) + residual);
        let actual = output.into_data();
        device.sync().unwrap();

        let expected = TensorData::from([[
            [0.0, 0.5527864],
            [1.4472136, 2.3416408],
            [0.0, 0.5527864],
            [1.4472136, 2.3416408],
        ]]);
        actual.assert_approx_eq::<FloatElem>(
            &expected,
            Tolerance::relative(1e-5).set_half_precision_relative(5e-3),
        );
        assert_group_norm_epilogue_fused(inspector);
    });
}

#[test]
fn group_norm_relu_shaped_graph_with_nonzero_scalars_falls_back() {
    let stream = test_stream();
    stream.executes(|| {
        let device: Device = Default::default();
        let input = TestTensor::<3>::from([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]]);
        device.sync().unwrap();

        let inspector = FusionInspector::install(stream);
        let normalized = group_norm(input, None, None, 2, 0.0);
        let mask = normalized.clone().lower_equal_elem(1.0);
        let actual = normalized.mask_fill(mask, 2.0).into_data();
        device.sync().unwrap();

        let expected =
            TensorData::from([[[2.0, 2.0], [2.0, 1.3416408], [2.0, 2.0], [2.0, 1.3416408]]]);
        actual.assert_approx_eq::<FloatElem>(
            &expected,
            Tolerance::relative(1e-5).set_half_precision_relative(5e-3),
        );
        assert_group_norm_epilogue_fused(inspector);
    });
}
