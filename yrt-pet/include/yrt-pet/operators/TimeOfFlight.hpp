/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#pragma once

#include "yrt-pet/utils/GPUUtils.cuh"

#include "yrt-pet/geometry/Constants.hpp"

#include <cmath>

namespace yrt
{
class TimeOfFlightHelper
{
public:
	// tof_bin_width_ps: unit of the TOF weights.
	//  - 0 (default): the weight is a density per mm of TOF position (the
	//    integral over the TOF position is 1).
	//  - > 0: the weight is a probability per TOF bin of this width (the
	//    density multiplied by the bin width in mm). Use this when the
	//    additive corrections (randoms, scatter) are given per TOF bin.
	HOST_DEVICE_CALLABLE explicit TimeOfFlightHelper(
	    float tof_width_ps, int tof_n_std = -1, float tof_bin_width_ps = 0.f)
	{
		const double tof_width_mm = tof_width_ps * SPEED_OF_LIGHT_MM_PS * 0.5;
		// FWHM = sigma 2 sqrt(2 ln 2)
		m_sigma = tof_width_mm / (2 * sqrtf(2 * logf(2)));
		if (tof_n_std <= 0)
		{
			m_truncWidth_mm = -1.f;
		}
		else
		{
			m_truncWidth_mm = tof_n_std * m_sigma;
		}
		m_norm = 1 / (std::sqrt(2 * PI) * m_sigma);
		m_binWidth_mm = 0.f;
		if (tof_bin_width_ps > 0.f)
		{
			m_binWidth_mm = tof_bin_width_ps * SPEED_OF_LIGHT_MM_PS * 0.5;
			m_norm *= m_binWidth_mm;
		}
	}

	HOST_DEVICE_CALLABLE float getSigma() const
	{
		return m_sigma;
	}

	HOST_DEVICE_CALLABLE float getTruncWidth() const
	{
		return m_truncWidth_mm;
	}

	HOST_DEVICE_CALLABLE float getNorm() const
	{
		return m_norm;
	}

	// TOF bin width as a length along the LOR (0: weights per mm)
	HOST_DEVICE_CALLABLE float getBinWidth_mm() const
	{
		return m_binWidth_mm;
	}

	// Length along the LOR that the TOF weights are expressed per: the TOF
	//  bin width, or 1 mm when the weights are densities per mm. Multiply a
	//  TOF density per mm (for example a TOF scatter estimate) by this value
	//  to bring it to the unit of the weights.
	HOST_DEVICE_CALLABLE float getWeightUnit_mm() const
	{
		return m_binWidth_mm > 0.f ? m_binWidth_mm : 1.f;
	}

	~TimeOfFlightHelper() = default;

	HOST_DEVICE_CALLABLE inline void getAlphaRange(float& alpha_min,
	                                               float& alpha_max,
	                                               float lorNorm,
	                                               float tofValue_ps) const
	{
		using namespace std;
		if (m_truncWidth_mm <= 0.f)
		{
			alpha_min = 0.0;
			alpha_max = 1.0;
		}
		else
		{
			const float tof_value_mm =
			    tofValue_ps * SPEED_OF_LIGHT_MM_PS_FLT * 0.5;
			alpha_min =
			    max(0.0, 0.5 + (tof_value_mm - m_truncWidth_mm) / lorNorm);
			alpha_max =
			    min(1.0, 0.5 + (tof_value_mm + m_truncWidth_mm) / lorNorm);
		}
	}

	HOST_DEVICE_CALLABLE inline float getWeight(float lorNorm,
	                                            float tofValue_ps,
	                                            float offLo_mm,
	                                            float offHi_mm) const
	{
		const float tof_value_mm = tofValue_ps * SPEED_OF_LIGHT_MM_PS_FLT * 0.5;
		const float pc = 0.5 * lorNorm + tof_value_mm;

		const float x_cent_norm = (0.5f * (offLo_mm + offHi_mm) - pc) / m_sigma;
		return exp(-0.5f * x_cent_norm * x_cent_norm) * m_norm;
	}

private:
	// FWHM
	float m_sigma;
	float m_truncWidth_mm;
	float m_norm;
	float m_binWidth_mm;
};
}  // namespace yrt
