// Map x map collisions with an offset (CUDA kernelCollideVoxelMapsDebug): voxel i of the OTHER map meets the voxel of THIS map that lies `off`
// further, per axis. false when that voxel is outside the map (it does not collide). The host rejects offsets of a whole axis or more first,
// so the sums cannot overflow.
bool shifted_index(uint i, uvec3 dim, ivec3 off, out uint target)
{
    const int x = int(i % dim.x) + off.x;
    const int y = int((i / dim.x) % dim.y) + off.y;
    const int z = int(i / (dim.x * dim.y)) + off.z;
    target = 0u;
    if (x < 0 || y < 0 || z < 0 || x >= int(dim.x) || y >= int(dim.y) || z >= int(dim.z))
        return false;
    target = (uint(z) * dim.y + uint(y)) * dim.x + uint(x);
    return true;
}
