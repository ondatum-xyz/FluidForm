//! The GPU host: f32 distances from the same program the CPU runs in f64.
use ff_core::{program::Program, wgsl};
use std::collections::HashMap;
use wgpu::{util::DeviceExt, BufferUsages as U};

pub struct Gpu {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    evaluators: HashMap<String, wgpu::ComputePipeline>,
    /// Shader modules made so far: what a test watches while parameters change.
    pub compiled: usize,
}

const EVALUATE: &str = "
@group(0) @binding(0) var<storage, read> k: array<f32>;
@group(0) @binding(1) var<storage, read> points: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> distances: array<f32>;

@compute @workgroup_size(64)
fn evaluate(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&points)) { distances[id.x] = ff_shape(points[id.x].xyz); }
}
";

/// Points per dispatch
const BATCH: usize = 1 << 20;

/// Parameters as the shader reads them; a buffer can't be empty.
pub fn params_f32(params: &[f64]) -> Vec<f32> {
    if params.is_empty() { vec![0.0] } else { params.iter().map(|v| *v as f32).collect() }
}

impl Gpu {
    pub async fn new() -> Result<Gpu, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        Gpu::on(instance, None).await
    }

    /// An adapter that can draw to `surface`, if one is given.
    pub async fn on(instance: wgpu::Instance, surface: Option<&wgpu::Surface<'_>>) -> Result<Gpu, String> {
        let adapter = instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance, compatible_surface: surface, ..Default::default()
        }).await.map_err(|e| format!("no GPU: {e}"))?;
        let (device, queue) = adapter.request_device(&wgpu::DeviceDescriptor::default()).await.map_err(|e| format!("no GPU device: {e}"))?;
        Ok(Gpu { instance, adapter, device, queue, evaluators: HashMap::new(), compiled: 0 })
    }

    pub fn shader(&mut self, text: String) -> wgpu::ShaderModule {
        self.compiled += 1;
        self.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(text.into()) })
    }

    /// The distance at each point. Compiles only for a structure not seen before.
    pub async fn eval(&mut self, program: &Program, params: &[f64], points: &[[f32; 3]]) -> Result<Vec<f32>, String> {
        let text = format!("{}{EVALUATE}", wgsl::emit(program));
        if !self.evaluators.contains_key(&text) {
            let module = self.shader(text.clone());
            let p = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None, layout: None, module: &module, entry_point: Some("evaluate"), compilation_options: Default::default(), cache: None,
            });
            self.evaluators.insert(text.clone(), p);
        }
        let pipeline = &self.evaluators[&text];
        let k = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents: bytemuck::cast_slice(&params_f32(params)), usage: U::STORAGE,
        });
        let mut out = Vec::with_capacity(points.len());
        for batch in points.chunks(BATCH) {
            let p: Vec<[f32; 4]> = batch.iter().map(|p| [p[0], p[1], p[2], 0.0]).collect();
            let points = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&p), usage: U::STORAGE });
            let size = 4 * batch.len() as u64;
            let make = |usage| self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
            let (d, read) = (make(U::STORAGE | U::COPY_SRC), make(U::COPY_DST | U::MAP_READ));
            let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None, layout: &pipeline.get_bind_group_layout(0),
                entries: &[&k, &points, &d].iter().enumerate()
                    .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect::<Vec<_>>(),
            });
            let mut e = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = e.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(batch.len().div_ceil(64) as u32, 1, 1);
            }
            e.copy_buffer_to_buffer(&d, 0, &read, 0, size);
            self.queue.submit([e.finish()]);
            out.extend(bytemuck::cast_slice::<u8, f32>(&self.read(&read).await?));
        }
        Ok(out)
    }

    async fn read(&self, b: &wgpu::Buffer) -> Result<Vec<u8>, String> {
        let done = std::sync::Arc::new(std::sync::Mutex::new((None, None::<std::task::Waker>)));
        let tell = done.clone();
        b.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let mut s = tell.lock().unwrap();
            s.0 = Some(r);
            if let Some(w) = s.1.take() { w.wake() }
        });
        // Waits here on the desktop; in a browser this returns at once and the await below waits.
        self.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| e.to_string())?;
        std::future::poll_fn(|cx| {
            let mut s = done.lock().unwrap();
            match s.0.take() {
                Some(r) => std::task::Poll::Ready(r),
                None => { s.1 = Some(cx.waker().clone()); std::task::Poll::Pending }
            }
        }).await.map_err(|e| format!("reading from the GPU: {e}"))?;
        let v = b.slice(..).get_mapped_range().map_err(|e| e.to_string())?.to_vec();
        b.unmap();
        Ok(v)
    }
}
