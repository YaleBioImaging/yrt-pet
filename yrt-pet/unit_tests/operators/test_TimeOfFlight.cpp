/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/geometry/Constants.hpp"
#include "yrt-pet/geometry/Line3D.hpp"
#include "yrt-pet/operators/TimeOfFlight.hpp"

#include "catch.hpp"
#include <cmath>
#include <iostream>

TEST_CASE("TOF", "[tof]")
{
	int random_seed = time(0);
	srand(random_seed);
	std::string rseed_str = "random_seed=" + std::to_string(random_seed);
	INFO(rseed_str);

	SECTION("width_0")
	{
		auto tofHelper = yrt::TimeOfFlightHelper(0.f, 3);
		yrt::Line3D lor{
		    yrt::Vector3D{rand() / (float)RAND_MAX, rand() / (float)RAND_MAX,
		                  rand() / (float)RAND_MAX},
		    yrt::Vector3D{rand() / (float)RAND_MAX, rand() / (float)RAND_MAX,
		                  rand() / (float)RAND_MAX}};
		double d_norm = (lor.point2 - lor.point1).getNorm();
		float tof_value_ps = (rand() / (float)RAND_MAX) * 0.5f - 0.5f;
		float amin, amax;
		tofHelper.getAlphaRange(amin, amax, d_norm, tof_value_ps);
		REQUIRE(amin == 0.);
		REQUIRE(amax == 1.);
	}

	SECTION("simple_geom")
	{
		float tof_width_ps = 95.f;
		auto tofHelper = yrt::TimeOfFlightHelper(tof_width_ps, 3);
		yrt::Line3D lor{yrt::Vector3D{-155.0, 118.75, 367.5},
		                yrt::Vector3D{155.0, 163.75, 373.5}};
		float d_norm = (lor.point2 - lor.point1).getNorm();
		float tof_value_ps = -408.f;
		float pix_pos_lo = 0.24f * d_norm;
		float pix_pos_hi = 0.25f * d_norm;
		float tof_weight =
		    tofHelper.getWeight(d_norm, tof_value_ps, pix_pos_lo, pix_pos_hi);
		REQUIRE(std::abs(tof_weight - 0.000543244) < 1e-4);
	}

	SECTION("bin_width_scales_weights")
	{
		const float tof_width_ps = 240.f;
		const float tof_bin_width_ps = 12.2f;
		const auto perMM = yrt::TimeOfFlightHelper(tof_width_ps, 3);
		const auto perBin =
		    yrt::TimeOfFlightHelper(tof_width_ps, 3, tof_bin_width_ps);
		const float binWidth_mm =
		    tof_bin_width_ps * yrt::SPEED_OF_LIGHT_MM_PS_FLT * 0.5f;

		REQUIRE(perMM.getBinWidth_mm() == 0.f);
		REQUIRE(perBin.getBinWidth_mm() == Approx(binWidth_mm));
		REQUIRE(perMM.getWeightUnit_mm() == 1.f);
		REQUIRE(perBin.getWeightUnit_mm() == Approx(binWidth_mm));
		REQUIRE(perBin.getSigma() == Approx(perMM.getSigma()));
		REQUIRE(perBin.getTruncWidth() == Approx(perMM.getTruncWidth()));

		const float d_norm = 400.f;
		for (const float tof_ps : {-300.f, 0.f, 150.f})
		{
			const float w_mm = perMM.getWeight(d_norm, tof_ps, 190.f, 196.f);
			const float w_bin = perBin.getWeight(d_norm, tof_ps, 190.f, 196.f);
			REQUIRE(w_bin == Approx(w_mm * binWidth_mm));
		}
	}

	SECTION("per_bin_weights_sum_to_one")
	{
		// For a point on the LOR, summing the per-bin weights over TOF
		//  values spaced by the bin width gives 1 (the per-mm weights would
		//  give 1 / bin width in mm)
		const float tof_bin_width_ps = 12.2f;
		const auto perBin = yrt::TimeOfFlightHelper(240.f, 3, tof_bin_width_ps);
		const float d_norm = 600.f;
		const float pos_mm = 0.5f * d_norm + 23.f;  // 23 mm off center
		double sum = 0.0;
		for (int k = -200; k <= 200; ++k)
		{
			sum += perBin.getWeight(d_norm, k * tof_bin_width_ps, pos_mm,
			                        pos_mm);
		}
		REQUIRE(sum == Approx(1.0).epsilon(1e-3));
	}
}
