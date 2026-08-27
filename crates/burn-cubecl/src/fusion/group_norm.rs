use super::{CubeFuser, OptimizationProvider, into_tensor};
use crate::{CubeRuntime, kernel};
use burn_cubecl_fusion::{CubeFusionHandle, FallbackOperation, optim::FusedOperation};
use burn_fusion::{
    FuserProperties, FuserStatus, OperationFuser,
    stream::{Context, ScalarId},
};
use burn_ir::{
    BaseOperationIr, GroupNormOpIr, ModuleOperationIr, NumericOperationIr, OperationIr, ScalarIr,
    TensorIr, TensorStatus,
};
use burn_std::DType;
use core::marker::PhantomData;
use serde::{Deserialize, Serialize};

pub(super) const NAME: &str = "GroupNormEpilogue";

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
enum Epilogue {
    Relu,
    AddRelu,
}

#[derive(Clone)]
pub(super) struct GroupNormFuser<R: CubeRuntime> {
    device: R::Device,
    group_norm: Option<GroupNormOpIr>,
    residual: Option<TensorIr>,
    mask: Option<TensorIr>,
    compare_value: Option<ScalarIr>,
    fill_value: Option<ScalarIr>,
    out: Option<TensorIr>,
    epilogue: Option<Epilogue>,
    len: usize,
    status: FuserStatus,
}

impl<R: CubeRuntime> GroupNormFuser<R> {
    pub(super) fn new(device: R::Device) -> Self {
        Self {
            device,
            group_norm: None,
            residual: None,
            mask: None,
            compare_value: None,
            fill_value: None,
            out: None,
            epilogue: None,
            len: 0,
            status: FuserStatus::Open,
        }
    }

    fn supports_kernel(&self, op: &GroupNormOpIr) -> bool {
        let client = R::client(&self.device);
        let hardware = &client.properties().hardware;
        op.input.dtype != DType::F64
            && hardware.max_cube_dim.0 >= 256
            && hardware.max_units_per_cube >= 256
    }

    fn fuse_after_group_norm(&mut self, operation: &OperationIr) {
        let group_norm = self.group_norm.as_ref().unwrap();
        match operation {
            OperationIr::NumericFloat(_, NumericOperationIr::Add(op)) => {
                let residual = if op.lhs.id == group_norm.out.id
                    && op.lhs.status == TensorStatus::ReadWrite
                {
                    Some(&op.rhs)
                } else if op.rhs.id == group_norm.out.id && op.rhs.status == TensorStatus::ReadWrite
                {
                    Some(&op.lhs)
                } else {
                    None
                };

                if let Some(residual) = residual
                    && residual.dtype == group_norm.input.dtype
                    && residual.shape == group_norm.input.shape
                    && op.out.shape == group_norm.input.shape
                {
                    self.residual = Some(residual.clone());
                    self.out = Some(op.out.clone());
                    self.len = 2;
                } else {
                    self.status = FuserStatus::Closed;
                }
            }
            _ => self.fuse_relu_compare(operation),
        }
    }

    fn fuse_relu_compare(&mut self, operation: &OperationIr) {
        let input = self
            .out
            .as_ref()
            .unwrap_or_else(|| &self.group_norm.as_ref().unwrap().out);
        match operation {
            OperationIr::NumericFloat(_, NumericOperationIr::LowerEqualElem(op))
                if op.lhs.id == input.id && op.lhs.status == TensorStatus::ReadOnly =>
            {
                self.mask = Some(op.out.clone());
                self.compare_value = Some(op.rhs);
                self.len += 1;
            }
            _ => self.status = FuserStatus::Closed,
        }
    }

    fn fuse_relu_fill(&mut self, operation: &OperationIr) {
        let input = self
            .out
            .as_ref()
            .unwrap_or_else(|| &self.group_norm.as_ref().unwrap().out);
        let mask = self.mask.as_ref().unwrap();
        match operation {
            OperationIr::BaseFloat(BaseOperationIr::MaskFill(op))
                if op.tensor.id == input.id
                    && op.tensor.status == TensorStatus::ReadWrite
                    && op.mask.id == mask.id
                    && op.mask.status == TensorStatus::ReadWrite =>
            {
                self.fill_value = Some(op.value);
                self.out = Some(op.out.clone());
                self.epilogue = Some(if self.residual.is_some() {
                    Epilogue::AddRelu
                } else {
                    Epilogue::Relu
                });
                self.len += 1;
            }
            _ => {}
        }
        self.status = FuserStatus::Closed;
    }
}

impl<R: CubeRuntime> OperationFuser<burn_cubecl_fusion::optim::CubeOptimization<R>>
    for GroupNormFuser<R>
{
    fn fuse(&mut self, operation: &OperationIr) {
        if self.status == FuserStatus::Closed {
            return;
        }
        if self.group_norm.is_none() {
            match operation {
                OperationIr::Module(ModuleOperationIr::GroupNorm(op))
                    if self.supports_kernel(op) =>
                {
                    self.group_norm = Some(op.clone());
                    self.len = 1;
                }
                _ => self.status = FuserStatus::Closed,
            }
        } else if self.mask.is_some() {
            self.fuse_relu_fill(operation);
        } else if self.residual.is_some() {
            self.fuse_relu_compare(operation);
        } else {
            self.fuse_after_group_norm(operation);
        }
    }

    fn finish(&mut self) -> burn_cubecl_fusion::optim::CubeOptimization<R> {
        burn_cubecl_fusion::optim::CubeOptimization::new(GroupNormOptimization {
            state: GroupNormOptimizationState {
                group_norm: self.group_norm.clone().unwrap(),
                residual: self.residual.clone(),
                compare_value: self.compare_value.unwrap(),
                fill_value: self.fill_value.unwrap(),
                out: self.out.clone().unwrap(),
                epilogue: self.epilogue.unwrap(),
            },
            runtime: PhantomData,
        })
    }

    fn reset(&mut self) {
        self.group_norm = None;
        self.residual = None;
        self.mask = None;
        self.compare_value = None;
        self.fill_value = None;
        self.out = None;
        self.epilogue = None;
        self.len = 0;
        self.status = FuserStatus::Open;
    }

    fn status(&self) -> FuserStatus {
        self.status
    }

    fn properties(&self) -> FuserProperties {
        FuserProperties {
            score: if self.epilogue.is_some() { 100 } else { 0 },
            ready: self.epilogue.is_some(),
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn clone_dyn(&self) -> Box<dyn OperationFuser<burn_cubecl_fusion::optim::CubeOptimization<R>>> {
        Box::new(self.clone())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct GroupNormOptimizationState {
    group_norm: GroupNormOpIr,
    residual: Option<TensorIr>,
    compare_value: ScalarIr,
    fill_value: ScalarIr,
    out: TensorIr,
    epilogue: Epilogue,
}

pub(super) struct GroupNormOptimization<R: CubeRuntime> {
    state: GroupNormOptimizationState,
    runtime: PhantomData<R>,
}

fn take_tensor<R: CubeRuntime>(
    context: &mut Context<CubeFusionHandle<R>>,
    relative: &TensorIr,
) -> crate::tensor::CubeTensor<R> {
    let global = context.tensors.get(&relative.id).unwrap().clone();
    let handle = context.handles.get_handle(&global.id, &relative.status);
    into_tensor(handle, global.shape)
}

fn scalar_value<R: CubeRuntime>(
    context: &Context<CubeFusionHandle<R>>,
    scalar: ScalarIr,
) -> ScalarIr {
    match scalar {
        ScalarIr::UInt(value) => *context
            .scalars
            .get(&ScalarId { value })
            .expect("fusion scalar must be bound"),
        scalar => scalar,
    }
}

impl<R: CubeRuntime> FusedOperation<R> for GroupNormOptimization<R> {
    const NAME: &'static str = self::NAME;
    type State = GroupNormOptimizationState;

    fn num_ops_fused(&self) -> usize {
        match self.state.epilogue {
            Epilogue::Relu => 3,
            Epilogue::AddRelu => 4,
        }
    }

    fn run(
        &mut self,
        context: &mut Context<CubeFusionHandle<R>>,
        fallback: &dyn Fn(usize) -> Box<dyn FallbackOperation<R>>,
    ) {
        let compare_value = scalar_value(context, self.state.compare_value).elem::<f64>();
        let fill_value = scalar_value(context, self.state.fill_value).elem::<f64>();
        if compare_value != 0.0 || fill_value != 0.0 {
            for index in 0..self.num_ops_fused() {
                fallback(index).run(context);
            }
            return;
        }

        let op = &self.state.group_norm;
        let input = take_tensor(context, &op.input);
        let gamma = op.gamma.as_ref().map(|tensor| take_tensor(context, tensor));
        let beta = op.beta.as_ref().map(|tensor| take_tensor(context, tensor));
        let residual = self
            .state
            .residual
            .as_ref()
            .map(|tensor| take_tensor(context, tensor));
        let epsilon = scalar_value(context, op.epsilon).elem::<f64>();
        let epilogue = match self.state.epilogue {
            Epilogue::Relu => kernel::GroupNormEpilogue::Relu,
            Epilogue::AddRelu => kernel::GroupNormEpilogue::AddRelu,
        };
        let output = kernel::group_norm_with_epilogue(
            input,
            gamma,
            beta,
            residual,
            op.num_groups,
            epsilon,
            epilogue,
        );
        let out = context.tensors.get(&self.state.out.id).unwrap();
        context.handles.register_handle(out.id, output.into());
    }

    fn to_state(&self) -> Self::State {
        self.state.clone()
    }

    fn from_state(_device: &R::Device, state: Self::State) -> Self {
        Self {
            state,
            runtime: PhantomData,
        }
    }
}

pub(super) struct GroupNormProvider;

impl<R: CubeRuntime> OptimizationProvider<R> for GroupNormProvider {
    type Operation = GroupNormOptimization<R>;

    fn fuser(&self, device: &R::Device) -> CubeFuser<R> {
        CubeFuser::new(GroupNormFuser::new(device.clone()))
    }
}
