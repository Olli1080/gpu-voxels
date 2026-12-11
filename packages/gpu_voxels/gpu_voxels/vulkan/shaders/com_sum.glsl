// Centre of mass sums (CUDA getCenterOfMass of the voxel maps): the number of occupied voxels inside the box [lower, upper) and the sums of
// their x, y and z coordinates. CUDA sums in 32 bits (the sums wrap for large maps); here they have 64 bits as lo / hi words. `result` is
// [count, x_lo, x_hi, y_lo, y_hi, z_lo, z_hi] and must be declared by the including shader before this file is included. Every thread adds
// into its own sums, the work group reduces them in shared memory, and one thread per group adds the group total with a carry.
uvec2 add64(uvec2 a, uint b)
{
    const uint lo = a.x + b;
    return uvec2(lo, a.y + (lo < a.x ? 1u : 0u));
}

uvec2 add64(uvec2 a, uvec2 b)
{
    const uint lo = a.x + b.x;
    return uvec2(lo, a.y + b.y + (lo < a.x ? 1u : 0u));
}

void atomic_add64(uint lo_index, uvec2 v)
{
    const uint old = atomicAdd(result[lo_index], v.x);
    const uint carry = (old + v.x) < old ? 1u : 0u;
    atomicAdd(result[lo_index + 1u], v.y + carry);
}

shared uint s_count[64];
shared uvec2 s_sum[64 * 3];

// Called by every invocation of the group (it contains barriers).
void reduce_and_store(uint count, uvec3 sum_lo, uvec3 sum_hi)
{
    const uint t = gl_LocalInvocationIndex;
    s_count[t] = count;
    s_sum[t * 3u + 0u] = uvec2(sum_lo.x, sum_hi.x);
    s_sum[t * 3u + 1u] = uvec2(sum_lo.y, sum_hi.y);
    s_sum[t * 3u + 2u] = uvec2(sum_lo.z, sum_hi.z);
    barrier();
    for (uint step = 32u; step > 0u; step >>= 1u)
    {
        if (t < step)
        {
            s_count[t] += s_count[t + step];
            for (uint a = 0u; a < 3u; ++a)
                s_sum[t * 3u + a] = add64(s_sum[t * 3u + a], s_sum[(t + step) * 3u + a]);
        }
        barrier();
    }
    if (t == 0u && s_count[0] != 0u)
    {
        atomicAdd(result[0], s_count[0]);
        atomic_add64(1u, s_sum[0]);
        atomic_add64(3u, s_sum[1]);
        atomic_add64(5u, s_sum[2]);
    }
}
