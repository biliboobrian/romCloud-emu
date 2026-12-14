struct U { a: array<vec4<u32>, 3> }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(6) var<storage, read_write> outb: array<u32>;
@compute @workgroup_size(8, 8)
fn compose(@builtin(global_invocation_id) gid: vec3<u32>) { outb[0] = u.a[0].x; }
