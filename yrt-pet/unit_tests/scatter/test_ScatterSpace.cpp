/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "catch.hpp"

#include "../test_utils.hpp"
#include "yrt-pet/geometry/Constants.hpp"
#include "yrt-pet/scatter/ScatterSpace.hpp"

#include <algorithm>
#include <cmath>
#include <random>

TEST_CASE("scatterspace", "[scatterspace]")
{
	SECTION("construction")
	{
		auto scanner = yrt::util::test::makeFakeScanner();

		// valid-parameters
		{
			// Require that this does not throw a
			REQUIRE_NOTHROW(yrt::ScatterSpace(*scanner, 10, 20, 30));

			yrt::ScatterSpace space(*scanner, 10, 20, 30);
			REQUIRE(space.getNumTOFBins() == 10);
			REQUIRE(space.getNumPlanes() == 20);
			REQUIRE(space.getNumAngles() == 30);
		}

		// invalid-parameters
		{
			// Zero TOF bins - check that it throws
			REQUIRE_THROWS(yrt::ScatterSpace(*scanner, 0, 20, 30));

			// Zero planes - check that it throws
			REQUIRE_THROWS(yrt::ScatterSpace(*scanner, 10, 0, 30));

			// Need more than one angle - check that it throws
			REQUIRE_THROWS(yrt::ScatterSpace(*scanner, 10, 20, 1));
		}
	}

	SECTION("properties")
	{
		auto scanner = yrt::util::test::makeFakeScanner();

		yrt::ScatterSpace space(*scanner, 10, 20, 30);

		// radius-diameter
		{
			REQUIRE(space.getRadius() == scanner->scannerRadius);
			REQUIRE(space.getDiameter() == scanner->scannerRadius * 2.0f);
		}

		// axialfov
		{
			REQUIRE(space.getAxialFOV() == scanner->axialFOV);
		}

		// maxtof
		{
			// "scanner diameter"/"speed of light"
			const float expectedMaxTOF_ps =
			    scanner->scannerRadius * 2.0f / yrt::SPEED_OF_LIGHT_MM_PS;
			REQUIRE(space.getMaxTOF_ps() == Approx(expectedMaxTOF_ps));
		}
	}

	SECTION("step-size")
	{
		auto scanner = yrt::util::test::makeFakeScanner();

		// 10-tof-bins
		{
			yrt::ScatterSpace space(*scanner, 10, 20, 30);

			REQUIRE(space.getTOFBinStep_ps() ==
			        Approx(space.getMaxTOF_ps() / 10.0f));
			REQUIRE(space.getAngleStep() == Approx(yrt::TWOPI_FLT / 30.0f));
			REQUIRE(space.getPlaneStep() == Approx(scanner->axialFOV / 20.0f));
		}

		// difference-grid
		{
			yrt::ScatterSpace space(*scanner, 5, 10, 15);

			REQUIRE(space.getTOFBinStep_ps() ==
			        Approx(space.getMaxTOF_ps() / 5.0f));
			REQUIRE(space.getAngleStep() == Approx(yrt::TWOPI_FLT / 15.0f));
			REQUIRE(space.getPlaneStep() == Approx(scanner->axialFOV / 10.0f));
		}
	}

	SECTION("index-bidirectionality")
	{
		auto scanner = yrt::util::test::makeFakeScanner();

		// tof-bin-tof-value
		{
			yrt::ScatterSpace space(*scanner, 10, 20, 30);
			float tof_step = space.getTOFBinStep_ps();

			for (size_t bin = 0; bin < 10; ++bin)
			{
				float expected_tof =
				    tof_step * (static_cast<float>(bin) + 0.5f);
				REQUIRE(space.getTOF_ps(bin) == Approx(expected_tof));

				// Test that getTOF_ps and nearest neighbor are consistent
				yrt::ScatterSpace::ScatterSpacePosition pos;
				pos.tof_ps = expected_tof;
				pos.planePosition1 = 0.0f;
				pos.angle1 = 0.0f;
				pos.planePosition2 = 0.0f;
				pos.angle2 = 0.0f;

				auto idx = space.getNearestNeighborIndex(pos);
				REQUIRE(idx.tofBin == bin);
			}
		}

		// plane-index-plane-pos
		{
			yrt::ScatterSpace space(*scanner, 10, 20, 30);
			float plane_step = space.getPlaneStep();
			float axial_fov = space.getAxialFOV();
			float plane_start = -axial_fov / 2.0f;

			for (size_t plane = 0; plane < 20; ++plane)
			{
				float expected_pos =
				    plane_start +
				    plane_step * (static_cast<float>(plane) + 0.5f);
				REQUIRE(space.getPlanePosition(plane) == Approx(expected_pos));

				// Test consistency with nearest neighbor
				yrt::ScatterSpace::ScatterSpacePosition pos;
				pos.tof_ps = space.getTOF_ps(5);  // Middle TOF bin
				pos.planePosition1 = expected_pos;
				pos.angle1 = 0.0f;
				pos.planePosition2 = expected_pos;
				pos.angle2 = 0.0f;

				auto idx = space.getNearestNeighborIndex(pos);
				REQUIRE(idx.planeIndex1 == plane);
				REQUIRE(idx.planeIndex2 == plane);
			}
		}

		// angle-index-angle-value
		{
			yrt::ScatterSpace space(*scanner, 10, 20, 30);
			float angle_step = space.getAngleStep();

			for (size_t angle = 0; angle < 30; ++angle)
			{
				float expected_angle =
				    angle_step * (static_cast<float>(angle) + 0.5f);
				REQUIRE(space.getAngle(angle) == Approx(expected_angle));

				// Test consistency with nearest neighbor
				yrt::ScatterSpace::ScatterSpacePosition pos;
				pos.tof_ps = space.getTOF_ps(5);
				pos.planePosition1 = 0.0f;
				pos.angle1 = expected_angle;
				pos.planePosition2 = 0.0f;
				pos.angle2 = expected_angle;

				auto idx = space.getNearestNeighborIndex(pos);
				REQUIRE(idx.angleIndex1 == angle);
				REQUIRE(idx.angleIndex2 == angle);
			}
		}
	}

	SECTION("wrapangle")
	{

		// between-0-and-2pi
		{
			REQUIRE(yrt::ScatterSpace::wrapAngle(0.0f) == Approx(0.0f));
			REQUIRE(yrt::ScatterSpace::wrapAngle(yrt::PI_FLT) ==
			        Approx(yrt::PI_FLT));
			REQUIRE(yrt::ScatterSpace::wrapAngle(2.0f * yrt::PI_FLT - 0.001f) ==
			        Approx(2.0f * yrt::PI_FLT - 0.001f));
		}

		// more-than-2pi
		{
			REQUIRE(yrt::ScatterSpace::wrapAngle(2.0f * yrt::PI_FLT + 0.5f) ==
			        Approx(0.5f));
			REQUIRE(yrt::ScatterSpace::wrapAngle(4.0f * yrt::PI_FLT + 1.0f) ==
			        Approx(1.0f));
		}

		// negative-angles
		{
			REQUIRE(yrt::ScatterSpace::wrapAngle(-0.5f) ==
			        Approx(2.0f * yrt::PI_FLT - 0.5f));
			REQUIRE(yrt::ScatterSpace::wrapAngle(-yrt::PI_FLT) ==
			        Approx(yrt::PI_FLT));
			REQUIRE(yrt::ScatterSpace::wrapAngle(-2.0f * yrt::PI_FLT - 0.3f) ==
			        Approx(2.0f * yrt::PI_FLT - 0.3f));
		}
	}

	SECTION("clamping")
	{
		auto scanner = yrt::util::test::makeFakeScanner();
		yrt::ScatterSpace space(*scanner, 10, 20, 30);

		// clamp-axialfov
		{
			float half_fov = space.getAxialFOV() / 2.0f;
			float plane_step = space.getPlaneStep();

			REQUIRE(space.clampPlanePosition(0.0f) == Approx(0.0f));
			REQUIRE(space.clampPlanePosition(half_fov - plane_step / 2) ==
			        Approx(half_fov - plane_step / 2));
			REQUIRE(space.clampPlanePosition(-half_fov + plane_step / 2) ==
			        Approx(-half_fov + plane_step / 2));

			// Test clamping at boundaries
			REQUIRE(space.clampPlanePosition(half_fov) ==
			        Approx(half_fov - plane_step / 2));
			REQUIRE(space.clampPlanePosition(-half_fov) ==
			        Approx(-half_fov + plane_step / 2));

			// Test beyond boundaries
			REQUIRE(space.clampPlanePosition(half_fov * 2.0f) ==
			        Approx(half_fov - plane_step / 2));
			REQUIRE(space.clampPlanePosition(-half_fov * 2.0f) ==
			        Approx(-half_fov + plane_step / 2));
		}

		// clamp-tof
		{
			float max_tof = space.getMaxTOF_ps();
			float tof_step = space.getTOFBinStep_ps();
			float half_step = tof_step / 2.0f;

			REQUIRE(space.clampTOF(half_step) == Approx(half_step));
			REQUIRE(space.clampTOF(max_tof - half_step) ==
			        Approx(max_tof - half_step));

			// Test clamping at boundaries
			REQUIRE(space.clampTOF(0.0f) == Approx(half_step));
			REQUIRE(space.clampTOF(max_tof) == Approx(max_tof - half_step));

			// Test beyond boundaries
			REQUIRE(space.clampTOF(-100.0f) == Approx(half_step));
			REQUIRE(space.clampTOF(max_tof * 2.0f) ==
			        Approx(max_tof - half_step));
		}
	}

	SECTION("nearestneighbor")
	{
		auto scanner = yrt::util::test::makeFakeScanner();

		yrt::ScatterSpace space(*scanner, 10, 20, 30);
		space.allocate();

		// Fill with pattern for testing
		for (size_t t = 0; t < 10; ++t)
		{
			for (size_t p1 = 0; p1 < 20; ++p1)
			{
				for (size_t a1 = 0; a1 < 30; ++a1)
				{
					for (size_t p2 = 0; p2 < 20; ++p2)
					{
						for (size_t a2 = 0; a2 < 30; ++a2)
						{
							float value =
							    static_cast<float>(t + p1 + a1 + p2 + a2);
							space.setValue(t, p1, a1, p2, a2, value);
						}
					}
				}
			}
		}

		// nearestneighbor-exact-centers
		{
			for (size_t t = 0; t < 10; ++t)
			{
				for (size_t p = 0; p < 20; ++p)
				{
					for (size_t a = 0; a < 30; ++a)
					{
						yrt::ScatterSpace::ScatterSpacePosition pos;
						pos.tof_ps = space.getTOF_ps(t);
						pos.planePosition1 = space.getPlanePosition(p);
						pos.angle1 = space.getAngle(a);
						pos.planePosition2 = space.getPlanePosition(p);
						pos.angle2 = space.getAngle(a);

						auto idx = space.getNearestNeighborIndex(pos);

						REQUIRE(idx.tofBin == t);
						REQUIRE(idx.planeIndex1 == p);
						REQUIRE(idx.angleIndex1 == a);
						REQUIRE(idx.planeIndex2 == p);
						REQUIRE(idx.angleIndex2 == a);
					}
				}
			}
		}

		// nearestneighbor-boundaries
		{
			float tofStep = space.getTOFBinStep_ps();

			// Test near lower TOF boundary
			yrt::ScatterSpace::ScatterSpacePosition pos1;
			pos1.tof_ps = tofStep * 0.49f;  // Just below first bin center
			pos1.planePosition1 = 0.0f;
			pos1.angle1 = 1.0f;
			pos1.planePosition2 = 0.0f;
			pos1.angle2 = 0.0f;

			auto idx1 = space.getNearestNeighborIndex(pos1);
			REQUIRE(idx1.tofBin == 0);

			// Test near upper TOF boundary
			yrt::ScatterSpace::ScatterSpacePosition pos2;
			pos2.tof_ps = space.getMaxTOF_ps() -
			              tofStep * 0.49f;  // Just below last bin center
			pos2.planePosition1 = 0.0f;
			pos1.angle1 = 0.0f;
			pos1.planePosition2 = 0.0f;
			pos1.angle2 = 1.0f;

			auto idx2 = space.getNearestNeighborIndex(pos2);
			REQUIRE(idx2.tofBin == 9);
		}

		// nearestneighbor-wrapped-angles
		{
			float angleStep = space.getAngleStep();

			// Test angle slightly below 0 (should wrap to near 2pi)
			yrt::ScatterSpace::ScatterSpacePosition pos;
			pos.tof_ps = space.getTOF_ps(5);
			pos.planePosition1 = 0.0f;
			pos.angle1 =
			    -angleStep * 0.3f;  // Should wrap to ~2pi - 0.3*angle_step
			pos.planePosition2 = 0.0f;
			pos.angle2 = 0.0f;

			auto idx = space.getNearestNeighborIndex(pos);
			REQUIRE(idx.angleIndex1 == 29);  // Last angle bin

			// Test angle slightly above 2pi
			pos.angle1 = 2.0f * yrt::PI_FLT + angleStep * 0.3f;
			idx = space.getNearestNeighborIndex(pos);
			REQUIRE(idx.angleIndex1 == 0);  // First angle bin
		}
	}

	SECTION("linearinterpolation")
	{
		auto scanner = yrt::util::test::makeFakeScanner();
		yrt::ScatterSpace space(*scanner, 2, 2, 4);
		space.allocate();

		// Set all values to 1.0
		space.clearProjections(1.0f);

		// interpolation-at-exact-centers
		{
			// Test at exact grid centers should return 1.0
			for (size_t t = 0; t < 2; ++t)
			{
				for (size_t p = 0; p < 2; ++p)
				{
					for (size_t a = 0; a < 2; ++a)
					{
						yrt::ScatterSpace::ScatterSpacePosition pos;
						pos.tof_ps = space.getTOF_ps(t);
						pos.planePosition1 = space.getPlanePosition(p);
						pos.angle1 = space.getAngle(a);
						pos.planePosition2 = space.getPlanePosition(p);
						pos.angle2 = space.getAngle(a);

						REQUIRE(space.getLinearInterpolationValue(pos) ==
						        Approx(1.0f));
					}
				}
			}
		}

		// interpolation-with-varying-values
		{
			// Set specific pattern
			space.setValue(0, 0, 0, 0, 0, 0.0f);
			space.setValue(1, 1, 1, 1, 1, 2.0f);

			// Test at the first point
			yrt::ScatterSpace::ScatterSpacePosition pos1;
			pos1.tof_ps = space.getTOF_ps(0);
			pos1.planePosition1 = space.getPlanePosition(0);
			pos1.angle1 = space.getAngle(0);
			pos1.planePosition2 = space.getPlanePosition(0);
			pos1.angle2 = space.getAngle(0);

			REQUIRE(space.getLinearInterpolationValue(pos1) == Approx(0.0f));

			// Test at the second point
			yrt::ScatterSpace::ScatterSpacePosition pos2;
			pos2.tof_ps = space.getTOF_ps(1);
			pos2.planePosition1 = space.getPlanePosition(1);
			pos2.angle1 = space.getAngle(1);
			pos2.planePosition2 = space.getPlanePosition(1);
			pos2.angle2 = space.getAngle(1);

			REQUIRE(space.getLinearInterpolationValue(pos2) == Approx(2.0f));
		}
	}

	SECTION("edgecases")
	{
		auto scanner = yrt::util::test::makeFakeScanner();

		// minimum-num-bins
		{
			yrt::ScatterSpace space(*scanner, 1, 1, 4);
			// Need at least 4 angles

			// Should still work without crashing
			REQUIRE(space.getNumTOFBins() == 1);
			REQUIRE(space.getNumPlanes() == 1);
			REQUIRE(space.getNumAngles() == 4);

			// Test nearest neighbor at various positions
			yrt::ScatterSpace::ScatterSpacePosition pos;
			pos.tof_ps = space.getTOF_ps(0);
			pos.planePosition1 = space.getPlanePosition(0);
			pos.angle1 = space.getAngle(0);
			pos.planePosition2 = space.getPlanePosition(0);
			pos.angle2 = space.getAngle(1);

			auto idx = space.getNearestNeighborIndex(pos);
			REQUIRE(idx.tofBin == 0);
			REQUIRE(idx.planeIndex1 == 0);
			REQUIRE(idx.planeIndex2 == 0);
		}

		// small-angle-step
		{
			yrt::ScatterSpace space(*scanner, 10, 10, 360);  // 1 degree steps

			REQUIRE(space.getAngleStep() ==
			        Approx(2.0f * yrt::PI_FLT / 360.0f));

			// Test angle wrapping still works
			yrt::ScatterSpace::ScatterSpacePosition pos;
			pos.tof_ps = space.getTOF_ps(5);
			pos.planePosition1 = 0.0f;
			pos.angle1 = 2.0f * yrt::PI_FLT + 0.01f;  // Slightly above 2pi
			pos.planePosition2 = 0.0f;
			pos.angle2 = 0.0f;

			auto idx = space.getNearestNeighborIndex(pos);
			REQUIRE(idx.angleIndex1 < 360);  // Should be valid
		}
	}

	SECTION("random-grid-sizes")
	{
		std::random_device rd;
		std::default_random_engine gen(rd());
		std::uniform_int_distribution<> sizeDistribution(4, 50);

		auto scanner = yrt::util::test::makeFakeScanner();

		constexpr int NumTrials = 10;
		for (int trial = 0; trial < NumTrials; trial++)
		{
			size_t numTOF = sizeDistribution(gen);
			size_t numPlanes = sizeDistribution(gen);
			size_t numAngles = sizeDistribution(gen);

			SECTION("random-grid-size-" + std::to_string(trial))
			{
				REQUIRE_NOTHROW(
				    yrt::ScatterSpace(*scanner, numTOF, numPlanes, numAngles));

				yrt::ScatterSpace space(*scanner, numTOF, numPlanes, numAngles);

				// Verify basic properties
				REQUIRE(space.getNumTOFBins() == numTOF);
				REQUIRE(space.getNumPlanes() == numPlanes);
				REQUIRE(space.getNumAngles() == numAngles);

				// Verify step sizes are consistent
				float tofStep = space.getTOFBinStep_ps();
				float angleStep = space.getAngleStep();
				float planeStep = space.getPlaneStep();

				REQUIRE(tofStep > 0.0f);
				REQUIRE(angleStep > 0.0f);
				REQUIRE(planeStep > 0.0f);

				// Test a few random positions
				std::uniform_real_distribution<float> tofDistribution(
				    0.0f, space.getMaxTOF_ps());
				std::uniform_real_distribution<float> planeDistribution(
				    -200.0f, 200.0f);  // Within ±axialFOV/2
				std::uniform_real_distribution<float> angleDistribution(
				    0.0f, 4.0f * yrt::PI_FLT);  // Test wrapping

				for (int j = 0; j < 5; j++)
				{
					yrt::ScatterSpace::ScatterSpacePosition pos;
					pos.tof_ps = tofDistribution(gen);
					pos.planePosition1 = planeDistribution(gen);
					pos.planePosition2 = planeDistribution(gen);
					pos.angle1 = angleDistribution(gen);
					pos.angle2 = angleDistribution(gen);

					// Nearest neighbor should not crash
					REQUIRE_NOTHROW(space.getNearestNeighborIndex(pos));

					auto idx = space.getNearestNeighborIndex(pos);

					// Verify indices are within bounds
					REQUIRE(idx.tofBin < numTOF);
					REQUIRE(idx.planeIndex1 < numPlanes);
					REQUIRE(idx.planeIndex2 < numPlanes);
					REQUIRE(idx.angleIndex1 < numAngles);
					REQUIRE(idx.angleIndex2 < numAngles);
				}
			}
		}
	}

	// Add this if you want to test the actual interpolation with values
	// We need a way to set values in the ScatterSpace
	SECTION("getters-and-setters")
	{
		// This test assumes we have a way to set values
		// You'll need to add a setValue method to your ScatterSpace class

		auto scanner = yrt::util::test::makeFakeScanner();
		yrt::ScatterSpace space(*scanner, 2, 2, 4);
		space.allocate();

		// Set a known pattern
		for (size_t t = 0; t < 2; ++t)
		{
			for (size_t p1 = 0; p1 < 2; ++p1)
			{
				for (size_t a1 = 0; a1 < 2; ++a1)
				{
					for (size_t p2 = 0; p2 < 2; ++p2)
					{
						for (size_t a2 = 0; a2 < 2; ++a2)
						{
							const float value = static_cast<float>(
							    t * 1000 + p1 * 100 + a1 * 10 + p2 + a2);
							space.setValue({t, p1, a1, p2, a2}, value);
						}
					}
				}
			}
		}

		// Verify we can retrieve values
		for (size_t t = 0; t < 2; ++t)
		{
			for (size_t p1 = 0; p1 < 2; ++p1)
			{
				for (size_t a1 = 0; a1 < 2; ++a1)
				{
					for (size_t p2 = 0; p2 < 2; ++p2)
					{
						for (size_t a2 = 0; a2 < 2; ++a2)
						{
							const float expected = static_cast<float>(
							    t * 1000 + p1 * 100 + a1 * 10 + p2 + a2);
							REQUIRE(space.getValue(t, p1, a1, p2, a2) ==
							        Approx(expected));
						}
					}
				}
			}
		}
	}

	SECTION("compute-cylindrical-from-points")
	{
		// Test a point on the cylinder
		yrt::Line3D lor{{300.0f, 0.0f, 50.0f}, {0.0f, 300.0f, -50.0f}};

		float planePosition1, angle1, planePosition2, angle2;
		yrt::ScatterSpace::computeCylindricalCoordinates(
		    lor, planePosition1, angle1, planePosition2, angle2);

		REQUIRE(planePosition1 == Approx(50.0f));
		REQUIRE(planePosition2 == Approx(-50.0f));

		// atan2(y=0, x=300) = 0
		REQUIRE(angle1 == Approx(0.0f));
		// atan2(y=300, x=0) = pi/2
		REQUIRE(angle2 == Approx(yrt::PIHALF_FLT));

		// Test angle wrapping
		lor.point1.x = -300.0f;
		yrt::ScatterSpace::computeCylindricalCoordinates(
		    lor, planePosition1, angle1, planePosition2, angle2);

		// Should be pi, not -pi
		REQUIRE(angle1 == Approx(yrt::PI_FLT));
	}

	SECTION("boundary-handling")
	{
		auto scanner = yrt::util::test::makeFakeScanner();
		yrt::ScatterSpace space(*scanner, 3, 3, 4);
		space.allocate();

		// Fill with test pattern
		for (size_t t = 0; t < 3; ++t)
		{
			for (size_t p1 = 0; p1 < 3; ++p1)
			{
				for (size_t a1 = 0; a1 < 3; ++a1)
				{
					for (size_t p2 = 0; p2 < 3; ++p2)
					{
						for (size_t a2 = 0; a2 < 3; ++a2)
						{
							space.setValue(
							    t, p1, a1, p2, a2,
							    static_cast<float>(t + p1 + a1 + p2 + a2));
						}
					}
				}
			}
		}

		// clamping-at-edges
		{
			// Test positions beyond FOV
			yrt::ScatterSpace::ScatterSpacePosition pos;
			pos.tof_ps = -100.0f;          // Below minimum
			pos.planePosition1 = -300.0f;  // Below FOV
			pos.planePosition2 = 300.0f;   // Above FOV
			pos.angle1 = 0.0f;
			pos.angle2 = 0.0f;

			// Should not crash
			REQUIRE_NOTHROW(space.getLinearInterpolationValue(pos));
			REQUIRE_NOTHROW(space.getNearestNeighborValue(pos));
		}

		// angle-wrapping-interpolation
		{
			// Test interpolation near 2pi boundary
			yrt::ScatterSpace::ScatterSpacePosition pos;
			pos.tof_ps = space.getTOF_ps(1);
			pos.planePosition1 = space.getPlanePosition(1);
			pos.planePosition2 = space.getPlanePosition(1);

			// Angle near 2pi should wrap to near 0
			pos.angle1 = 2.0f * yrt::PI_FLT + space.getAngleStep() * 0.3f;
			pos.angle2 = 2.0f * yrt::PI_FLT + space.getAngleStep() * 0.3f;

			REQUIRE_NOTHROW(space.getLinearInterpolationValue(pos));

			// Should give same result as equivalent angle near 0
			yrt::ScatterSpace::ScatterSpacePosition pos2 = pos;
			pos2.angle1 = space.getAngleStep() * 0.3f;
			pos2.angle2 = space.getAngleStep() * 0.3f;

			// Due to floating point rounding, they might not be exactly equal
			// but should be very close
			float val1 = space.getLinearInterpolationValue(pos);
			float val2 = space.getLinearInterpolationValue(pos2);
			REQUIRE(std::abs(val1 - val2) < 0.001f);
		}
	}

	SECTION("histogram-bin-tof")
	{
		auto scanner = yrt::util::test::makeFakeScanner();

		// Two detectors on different angles and, if possible, rings
		const yrt::det_id_t d1 = 0;
		yrt::det_id_t d2 = scanner->detsPerRing / 3;
		if (scanner->numRings > 1)
		{
			d2 += scanner->detsPerRing;
		}
		REQUIRE(d2 < scanner->getNumDets());

		constexpr size_t NumTOFBins = 6;
		yrt::ScatterSpace space(*scanner, NumTOFBins, 4, 16);
		space.allocate();

		// Each TOF bin holds a constant, different value
		auto valueOfTOFBin = [](size_t t)
		{ return 10.0f * static_cast<float>(t + 1); };
		for (size_t t = 0; t < NumTOFBins; ++t)
		{
			for (size_t p1 = 0; p1 < 4; ++p1)
			{
				for (size_t a1 = 0; a1 < 16; ++a1)
				{
					for (size_t p2 = 0; p2 < 4; ++p2)
					{
						for (size_t a2 = 0; a2 < 16; ++a2)
						{
							space.setValue(t, p1, a1, p2, a2,
							               valueOfTOFBin(t));
						}
					}
				}
			}
		}

		// negative-tof-swaps-detectors
		{
			for (const float tof_ps : {35.0f, 120.0f, 400.0f})
			{
				const yrt::histo_bin_t binPos =
				    yrt::det_pair_tof_t{d1, d2, tof_ps};
				const yrt::histo_bin_t binNeg =
				    yrt::det_pair_tof_t{d2, d1, -tof_ps};

				const auto posPos =
				    space.histogramBinToScatterSpacePosition(binPos);
				const auto posNeg =
				    space.histogramBinToScatterSpacePosition(binNeg);

				REQUIRE(posNeg.tof_ps == Approx(tof_ps));
				REQUIRE(posNeg.tof_ps == Approx(posPos.tof_ps));
				REQUIRE(posNeg.planePosition1 ==
				        Approx(posPos.planePosition1));
				REQUIRE(posNeg.angle1 == Approx(posPos.angle1));
				REQUIRE(posNeg.planePosition2 ==
				        Approx(posPos.planePosition2));
				REQUIRE(posNeg.angle2 == Approx(posPos.angle2));

				REQUIRE(space.getProjectionValueFromHistogramBin(binNeg) ==
				        Approx(space.getProjectionValueFromHistogramBin(binPos)));
			}
		}

		// positive-tof-keeps-detector-order
		{
			const yrt::histo_bin_t binTOF =
			    yrt::det_pair_tof_t{d1, d2, 200.0f};
			const yrt::histo_bin_t binNoTOF = yrt::det_pair_t{d1, d2};

			const auto posTOF = space.histogramBinToScatterSpacePosition(binTOF);
			const auto posNoTOF =
			    space.histogramBinToScatterSpacePosition(binNoTOF);

			REQUIRE(posTOF.tof_ps == Approx(200.0f));
			REQUIRE(posNoTOF.tof_ps == Approx(0.0f));
			REQUIRE(posTOF.planePosition1 == Approx(posNoTOF.planePosition1));
			REQUIRE(posTOF.angle1 == Approx(posNoTOF.angle1));
			REQUIRE(posTOF.planePosition2 == Approx(posNoTOF.planePosition2));
			REQUIRE(posTOF.angle2 == Approx(posNoTOF.angle2));
		}

		// lookup-at-tof-bin-centers
		{
			for (size_t t = 0; t < NumTOFBins; ++t)
			{
				const float tof_ps = space.getTOF_ps(t);
				const yrt::histo_bin_t binPos =
				    yrt::det_pair_tof_t{d1, d2, tof_ps};
				const yrt::histo_bin_t binNeg =
				    yrt::det_pair_tof_t{d1, d2, -tof_ps};

				REQUIRE(space.getProjectionValueFromHistogramBin(binPos) ==
				        Approx(valueOfTOFBin(t)));
				REQUIRE(space.getProjectionValueFromHistogramBin(binNeg) ==
				        Approx(valueOfTOFBin(t)));
			}
		}

		// lookup-between-tof-bin-centers
		{
			// Halfway between bins 1 and 2 is the average of the two
			const float tof_ps =
			    0.5f * (space.getTOF_ps(1) + space.getTOF_ps(2));
			const yrt::histo_bin_t bin = yrt::det_pair_tof_t{d2, d1, -tof_ps};
			REQUIRE(space.getProjectionValueFromHistogramBin(bin) ==
			        Approx(0.5f * (valueOfTOFBin(1) + valueOfTOFBin(2))));
		}

		// lookup-beyond-tof-range-clamps
		{
			const float tof_ps = 2.0f * space.getMaxTOF_ps();
			const yrt::histo_bin_t binPos =
			    yrt::det_pair_tof_t{d1, d2, tof_ps};
			const yrt::histo_bin_t binNeg =
			    yrt::det_pair_tof_t{d1, d2, -tof_ps};
			REQUIRE(space.getProjectionValueFromHistogramBin(binPos) ==
			        Approx(valueOfTOFBin(NumTOFBins - 1)));
			REQUIRE(space.getProjectionValueFromHistogramBin(binNeg) ==
			        Approx(valueOfTOFBin(NumTOFBins - 1)));
		}
	}

	SECTION("histogram-bin-single-tof-bin")
	{
		auto scanner = yrt::util::test::makeFakeScanner();
		const yrt::det_id_t d1 = 0;
		const yrt::det_id_t d2 = scanner->detsPerRing / 3;

		yrt::ScatterSpace space(*scanner, 1, 4, 16);
		space.allocate();
		space.clearProjections(3.0f);

		// With one TOF bin, the TOF value of the event does not matter
		for (const float tof_ps : {-500.0f, -50.0f, 0.0f, 50.0f, 500.0f})
		{
			const yrt::histo_bin_t bin = yrt::det_pair_tof_t{d1, d2, tof_ps};
			REQUIRE(space.getProjectionValueFromHistogramBin(bin) ==
			        Approx(3.0f));
		}
		const yrt::histo_bin_t binNoTOF = yrt::det_pair_t{d1, d2};
		REQUIRE(space.getProjectionValueFromHistogramBin(binNoTOF) ==
		        Approx(3.0f));
	}

	// TODO: Add test for reading and writing files
}
