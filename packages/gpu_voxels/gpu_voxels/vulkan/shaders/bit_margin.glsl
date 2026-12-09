// Windowed type collision of two 256-bit vectors: the exact result of CUDA bitMarginCollisionCheck(v1, v2, &collisions, margin, 0)
// (helpers/BitVector.cuhpp), computed per bit instead of with the 64-bit sliding buffer of CUDA.
//
// CUDA ANDs every byte of v1 with a 64-bit window of v2 (4 bytes before, 4 bytes from the byte on) in 2 * margin + 1 shifts; v2 byte 0
// is masked with 0xF0 first (only the swept volume ids >= 4 of v2 count). Written per bit this gives, for every bit p of v1:
//     collided(p) = v1[p] && any v2'[q] with p - margin <= q <= p + min(margin, 31 - (p % 8))   (0 <= q < 256)
// where v2' is v2 without bits 0..3. The upper bound is the end of the 64-bit buffer (it only matters for margin > 24). The bits 0..3 of
// v1 are NOT masked, as in CUDA: with a margin they can collide with the swept volume ids 4 .. 3 + margin of v2.
// margin 0 is the plain AND of v1 and v2'. The margin must not exceed 32 (the buffer half; the CUDA code is undefined above).

bool bit_margin_any_in_range(uint v[8], int lo, int hi)
{
    lo = max(lo, 0);
    hi = min(hi, 255);
    if (lo > hi)
        return false;
    for (int w = lo >> 5; w <= (hi >> 5); ++w)
    {
        uint mask = 0xFFFFFFFFu;
        if (w == (lo >> 5))
            mask &= 0xFFFFFFFFu << uint(lo & 31);
        if (w == (hi >> 5))
            mask &= 0xFFFFFFFFu >> uint(31 - (hi & 31));
        uint word = v[w];
        if (w == 0)
            word &= 0xFFFFFFF0u; // v2': no bits 0..3
        if ((word & mask) != 0u)
            return true;
    }
    return false;
}

/// \return true if any bit collides; `collided` receives the colliding bits of v1.
bool bit_margin_collision(uint v1[8], uint v2[8], uint margin, out uint collided[8])
{
    bool any_collision = false;
    for (uint w = 0u; w < 8u; ++w)
    {
        collided[w] = 0u;
        uint bits = v1[w];
        while (bits != 0u)
        {
            const int j = findLSB(bits);
            bits &= bits - 1u;
            const int p = int(w * 32u) + j;
            const int hi = p + min(int(margin), 31 - (p & 7));
            if (bit_margin_any_in_range(v2, p - int(margin), hi))
            {
                collided[w] |= 1u << uint(j);
                any_collision = true;
            }
        }
    }
    return any_collision;
}
