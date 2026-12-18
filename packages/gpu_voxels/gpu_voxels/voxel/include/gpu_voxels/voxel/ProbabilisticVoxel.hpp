// this is for emacs file handling -*- mode: c++; indent-tabs-mode: nil -*-

// -- BEGIN LICENSE BLOCK ----------------------------------------------
// This file is part of the GPU Voxels Software Library.
//
// This program is free software licensed under the CDDL
// (COMMON DEVELOPMENT AND DISTRIBUTION LICENSE Version 1.0).
// You can find a copy of this license in LICENSE.txt in the top
// directory of the source code.
//
// © Copyright 2014 FZI Forschungszentrum Informatik, Karlsruhe, Germany
//
// -- END LICENSE BLOCK ------------------------------------------------

//----------------------------------------------------------------------
/*!\file
 *
 * \author  Florian Drews
 * \date    2014-07-08
 *
 */
 //----------------------------------------------------------------------/*
#ifndef GPU_VOXELS_VOXEL_PROBABILISTIC_VOXEL_HPP_INCLUDED
#define GPU_VOXELS_VOXEL_PROBABILISTIC_VOXEL_HPP_INCLUDED

#include "ProbabilisticVoxel.h"

namespace gpu_voxels {

	__host__ __device__
	inline ProbabilisticVoxel::ProbabilisticVoxel() :
		m_occupancy(UNKNOWN_PROBABILITY)
	{}

	__host__ __device__
	inline ProbabilisticVoxel::ProbabilisticVoxel(Probability p) :
		m_occupancy(p)
	{}

	__host__ __device__
	inline ProbabilisticVoxel::~ProbabilisticVoxel() = default;

	__host__ __device__
	inline Probability ProbabilisticVoxel::updatedOccupancy(const Probability old, const Probability occupancy)
	{
		// watch out for overflow: cast to int32_t
		// in case the voxel was previously unknown, we have to start at 0.5 probability
		if (old == UNKNOWN_PROBABILITY)
			return occupancy;
		return static_cast<Probability>(std::clamp(static_cast<int32_t>(old) + static_cast<int32_t>(occupancy), static_cast<int32_t>(MIN_PROBABILITY), static_cast<int32_t>(MAX_PROBABILITY)));
	}

	__host__ __device__
	inline Probability ProbabilisticVoxel::updateOccupancy(const Probability occupancy)
	{
		m_occupancy = updatedOccupancy(m_occupancy, occupancy);
		return m_occupancy;
	}

	__host__ __device__
	inline Probability ProbabilisticVoxel::atomicUpdateOccupancy(const Probability occupancy)
	{
#ifdef __CUDA_ARCH__
		// A byte has no atomic operation: compare-and-swap on the aligned 32 bit word that holds it; the three other bytes are written back unchanged.
		static_assert(sizeof(ProbabilisticVoxel) == 1, "atomicUpdateOccupancy works on a one byte voxel");
		const size_t address = reinterpret_cast<size_t>(&m_occupancy);
		unsigned int* word = reinterpret_cast<unsigned int*>(address & ~size_t(3));
		const unsigned int shift = static_cast<unsigned int>(address & 3u) * 8u;
		unsigned int seen = *reinterpret_cast<volatile unsigned int*>(word);
		for (;;)
		{
			const Probability old = static_cast<Probability>((seen >> shift) & 0xFFu);
			const Probability updated = updatedOccupancy(old, occupancy);
			const unsigned int wanted = (seen & ~(0xFFu << shift)) | (static_cast<unsigned int>(static_cast<uint8_t>(updated)) << shift);
			const unsigned int before = atomicCAS(word, seen, wanted);
			if (before == seen)
				return updated;
			seen = before;
		}
#else
		return updateOccupancy(occupancy);
#endif
	}

	__host__ __device__
	inline Probability& ProbabilisticVoxel::occupancy()
	{
		return m_occupancy;
	}

	__host__ __device__
	inline const Probability& ProbabilisticVoxel::occupancy() const
	{
		return m_occupancy;
	}

	__host__ __device__
	inline Probability ProbabilisticVoxel::getOccupancy() const
	{
		return m_occupancy;
	}

	__host__ __device__
		inline void ProbabilisticVoxel::insert(const BitVoxelMeaning voxel_meaning)
	{
		switch (voxel_meaning) {
		case eBVM_FREE:
			updateOccupancy(cSENSOR_MODEL_FREE);
			break;
		case eBVM_COLLISION:
		case eBVM_OCCUPIED:
			updateOccupancy(cSENSOR_MODEL_OCCUPIED);
			break;
		case eBVM_UNKNOWN:
		case eBVM_UNDEFINED:
			m_occupancy = UNKNOWN_PROBABILITY;
			break;
		default:
			if (voxel_meaning <= eBVM_SWEPT_VOLUME_END && voxel_meaning >= eBVM_SWEPT_VOLUME_START)
			{
				updateOccupancy(static_cast<int32_t>(voxel_meaning) - eBVM_UNCERTAIN_OCC_PROB);
				// eBVM_UNCERTAIN_OCC_PROB = 129 is used to shift the values to the middle of the available probability range
			}
			else 
			{
				m_occupancy = UNKNOWN_PROBABILITY;
			}
		}
	}

	__host__ __device__
	inline void ProbabilisticVoxel::atomicInsert(const BitVoxelMeaning voxel_meaning)
	{
		switch (voxel_meaning) {
		case eBVM_FREE:
			atomicUpdateOccupancy(cSENSOR_MODEL_FREE);
			break;
		case eBVM_COLLISION:
		case eBVM_OCCUPIED:
			atomicUpdateOccupancy(cSENSOR_MODEL_OCCUPIED);
			break;
		case eBVM_UNKNOWN:
		case eBVM_UNDEFINED:
			m_occupancy = UNKNOWN_PROBABILITY;
			break;
		default:
			if (voxel_meaning <= eBVM_SWEPT_VOLUME_END && voxel_meaning >= eBVM_SWEPT_VOLUME_START)
				atomicUpdateOccupancy(static_cast<Probability>(static_cast<int32_t>(voxel_meaning) - eBVM_UNCERTAIN_OCC_PROB));
			else
				m_occupancy = UNKNOWN_PROBABILITY;
		}
	}

	__host__ __device__
	inline bool ProbabilisticVoxel::isOccupied(float col_threshold) const
	{
		return static_cast<float>(m_occupancy) >= col_threshold;
	}

	__host__ __device__
	inline ProbabilisticVoxel ProbabilisticVoxel::reduce(const ProbabilisticVoxel voxel, const ProbabilisticVoxel other_voxel)
	{
		ProbabilisticVoxel res = voxel;
		res.updateOccupancy(other_voxel.getOccupancy());
		return res;
	}

} // end of ns
#endif