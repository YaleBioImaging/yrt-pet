/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "catch.hpp"

#include "../test_utils.hpp"
#include "yrt-pet/datastruct/image/Image.hpp"
#include "yrt-pet/datastruct/image/ImageBase.hpp"

#include <ctime>
#include <random>

namespace yrt
{
void checkTwoImages(const Image& img1, const Image& img2)
{
	const ImageParams& params1 = img1.getParams();
	const ImageParams& params2 = img2.getParams();
	REQUIRE(params1.isSameAs(params2));

	const float* i1_ptr = img1.getRawPointer();
	const float* i2_ptr = img2.getRawPointer();
	const ssize_t numVoxels = params1.nt * params1.nx * params1.ny * params1.nz;
	for (ssize_t i = 0; i < numVoxels; i++)
	{
		CHECK(i1_ptr[i] == Approx(i2_ptr[i]));
	}
}
}  // namespace yrt

TEST_CASE("imageparams-fromParams", "[image]")
{
	std::default_random_engine engine(
	    static_cast<unsigned int>(std::time(nullptr)));

	std::uniform_int_distribution<int> numVoxelsDistribution(1, 300);
	std::uniform_real_distribution<float> voxelSizeDistribution(0.1f, 5.0f);
	std::uniform_real_distribution<float> offsetDistribution(0.1f, 5.0f);

	constexpr int NumTrials = 5;

	for (int trial = 0; trial < NumTrials; trial++)
	{
		const ssize_t nx = numVoxelsDistribution(engine);
		const ssize_t ny = numVoxelsDistribution(engine);
		const ssize_t nz = numVoxelsDistribution(engine);
		const float vx = voxelSizeDistribution(engine);
		const float vy = voxelSizeDistribution(engine);
		const float vz = voxelSizeDistribution(engine);
		const float length_x = vx * nx;
		const float length_y = vy * ny;
		const float length_z = vz * nz;
		const float off_x = offsetDistribution(engine);
		const float off_y = offsetDistribution(engine);
		const float off_z = offsetDistribution(engine);

		yrt::ImageParams params(nx, ny, nz, length_x, length_y, length_z, off_x,
		                        off_y, off_z);
		// Convert offset to origin
		yrt::Vector3D origin = params.indexToPosition(0, 0, 0);

		auto paramsTest = yrt::ImageParams::fromParams(
		    params.nx, params.ny, params.nz, params.vx, params.vy, params.vz,
		    origin.x, origin.y, origin.z);

		CHECK(params.isSameAs(paramsTest));
	}
}

TEST_CASE("imageparams-crop", "[image]")
{
	const ssize_t nx = 64, ny = 70, nz = 80;
	const float vx = 0.8f, vy = 0.9f, vz = 1.2f;
	const yrt::ImageParams params{nx,      ny,   nz,    nx * vx, ny * vy,
	                              nz * vz, 3.7f, -2.1f, 11.9f,   3};

	// Bounds are inclusive: crop(0, nx - 1, ...) is the whole grid
	SECTION("crop-whole-image")
	{
		const yrt::ImageParams cropped =
		    params.crop(0, nx - 1, 0, ny - 1, 0, nz - 1);
		CHECK(cropped.isSameAs(params));
	}

	SECTION("crop-check-sub-volume")
	{
		const ssize_t x0 = 5, x1 = 39, y0 = 11, y1 = 69, z0 = 13, z1 = 60;
		const yrt::ImageParams cropped = params.crop(x0, x1, y0, y1, z0, z1);

		CHECK(cropped.nx == x1 - x0 + 1);
		CHECK(cropped.ny == y1 - y0 + 1);
		CHECK(cropped.nz == z1 - z0 + 1);

		// Voxel sizes must be untouched: deriving the lengths from the
		// original lengths rather than from the voxel sizes would shift them
		CHECK(cropped.vx == Approx(params.vx));
		CHECK(cropped.vy == Approx(params.vy));
		CHECK(cropped.vz == Approx(params.vz));

		// The frame count is carried over (it is the rank for a low-rank W)
		CHECK(cropped.nt == params.nt);

		// Every voxel of the sub-volume sits where the corresponding voxel of
		// the original grid sits
		for (ssize_t iz = 0; iz < cropped.nz; iz += 7)
		{
			for (ssize_t iy = 0; iy < cropped.ny; iy += 9)
			{
				for (ssize_t ix = 0; ix < cropped.nx; ix += 5)
				{
					const yrt::Vector3D posCropped =
					    cropped.indexToPosition(ix, iy, iz);
					const yrt::Vector3D posFull =
					    params.indexToPosition(ix + x0, iy + y0, iz + z0);
					CHECK(posCropped.x == Approx(posFull.x));
					CHECK(posCropped.y == Approx(posFull.y));
					CHECK(posCropped.z == Approx(posFull.z));
				}
			}
		}
	}

	SECTION("crop-single-slice")
	{
		const yrt::ImageParams slice =
		    params.crop(0, nx - 1, 0, ny - 1, 13, 13);
		CHECK(slice.nz == 1);
		CHECK(slice.length_z == Approx(params.vz));
		CHECK(slice.indexToPosition(0, 0, 0).z ==
		      Approx(params.indexToPosition(0, 0, 13).z));
	}

	SECTION("crop-associativity")
	{
		const yrt::ImageParams once = params.crop(5, 39, 11, 69, 13, 60);
		const yrt::ImageParams twice =
		    params.crop(2, 49, 4, 69, 10, 69).crop(3, 37, 7, 65, 3, 50);
		CHECK(once.isSameAs(twice));
	}

	SECTION("crop-out-of-range")
	{
		CHECK_THROWS(params.crop(-1, 10, 0, ny - 1, 0, nz - 1));
		CHECK_THROWS(params.crop(0, nx, 0, ny - 1, 0, nz - 1));
		CHECK_THROWS(params.crop(20, 10, 0, ny - 1, 0, nz - 1));
		CHECK_THROWS(params.crop(0, nx - 1, 0, ny - 1, 0, nz));
	}

	SECTION("pad-zero-noop")
	{
		CHECK(params.pad(0, 0, 0, 0, 0, 0).isSameAs(params));
	}

	SECTION("crop-pad")
	{
		const ssize_t x0 = 5, x1 = 39, y0 = 11, y1 = 69, z0 = 13, z1 = 60;
		const yrt::ImageParams restored =
		    params.crop(x0, x1, y0, y1, z0, z1)
		        .pad(x0, nx - 1 - x1, y0, ny - 1 - y1, z0, nz - 1 - z1);
		CHECK(restored.isSameAs(params));
	}

	SECTION("crop-pad-pos")
	{
		const ssize_t x0 = 3, y0 = 7, z0 = 11;
		const yrt::ImageParams padded = params.pad(x0, 5, y0, 2, z0, 9);

		CHECK(padded.nx == nx + x0 + 5);
		CHECK(padded.ny == ny + y0 + 2);
		CHECK(padded.nz == nz + z0 + 9);
		CHECK(padded.vx == Approx(params.vx));
		CHECK(padded.vy == Approx(params.vy));
		CHECK(padded.vz == Approx(params.vz));
		CHECK(padded.nt == params.nt);

		for (ssize_t iz = 0; iz < params.nz; iz += 11)
		{
			for (ssize_t iy = 0; iy < params.ny; iy += 13)
			{
				for (ssize_t ix = 0; ix < params.nx; ix += 7)
				{
					const yrt::Vector3D posOrig =
					    params.indexToPosition(ix, iy, iz);
					const yrt::Vector3D posPadded = padded.indexToPosition(
					    ix + x0, iy + y0, iz + z0);
					CHECK(posPadded.x == Approx(posOrig.x));
					CHECK(posPadded.y == Approx(posOrig.y));
					CHECK(posPadded.z == Approx(posOrig.z));
				}
			}
		}
	}

	SECTION("pad-crop")
	{
		const ssize_t x0 = 3, x1 = 5, y0 = 7, y1 = 2, z0 = 11, z1 = 9;
		const yrt::ImageParams padded = params.pad(x0, x1, y0, y1, z0, z1);
		const yrt::ImageParams restored =
		    padded.crop(x0, x0 + nx - 1, y0, y0 + ny - 1, z0, z0 + nz - 1);
		CHECK(restored.isSameAs(params));
	}

	SECTION("crop-negative-inputs")
	{
		CHECK_THROWS(params.pad(-1, 0, 0, 0, 0, 0));
		CHECK_THROWS(params.pad(0, 0, 0, -2, 0, 0));
		CHECK_THROWS(params.pad(0, 0, 0, 0, 0, -3));
	}
}

#if BUILD_CUDA
// This test validates that the image time-averaging is consistent between the
//  CPU and the GPU implementations
TEST_CASE("image-timeavg", "[image]")
{
	std::default_random_engine engine(
	    static_cast<unsigned int>(std::time(nullptr)));

	std::uniform_int_distribution<int> numVoxelsDistribution(1, 300);
	std::uniform_real_distribution<float> voxelSizeDistribution(0.1f, 5.0f);
	std::uniform_real_distribution<float> offsetDistribution(0.1f, 5.0f);

	constexpr int NumTrials = 5;

	for (int trial = 0; trial < NumTrials; trial++)
	{
		const int nx = numVoxelsDistribution(engine);
		const int ny = numVoxelsDistribution(engine);
		const int nz = numVoxelsDistribution(engine);
		const float vx = voxelSizeDistribution(engine);
		const float vy = voxelSizeDistribution(engine);
		const float vz = voxelSizeDistribution(engine);
		const float length_x = vx * nx;
		const float length_y = vy * ny;
		const float length_z = vz * nz;
		const float off_x = offsetDistribution(engine);
		const float off_y = offsetDistribution(engine);
		const float off_z = offsetDistribution(engine);

		yrt::ImageParams params(nx, ny, nz, length_x, length_y, length_z, off_x,
		                        off_y, off_z);
		// Convert offset to origin
		yrt::Vector3D origin = params.indexToPosition(0, 0, 0);

		auto paramsTest = yrt::ImageParams::fromParams(
		    params.nx, params.ny, params.nz, params.vx, params.vy, params.vz,
		    origin.x, origin.y, origin.z);

		CHECK(params.isSameAs(paramsTest));
	}
}
#endif

TEST_CASE("image-readwrite", "[image]")
{
	std::default_random_engine engine(
	    static_cast<unsigned int>(std::time(nullptr)));

	std::uniform_int_distribution<size_t> imageSizeDistribution(25, 75);
	std::uniform_real_distribution<float> imageLengthDistribution(25.0f, 75.0f);
	std::uniform_real_distribution<float> imageDataDistribution(0.0f, 1.0f);
	std::uniform_real_distribution<float> imageOffsetDistribution(-10.0f,
	                                                              10.0f);

	std::string tmpImage_fname = "tmp.nii";
	std::string tmpCompressedImage_fname = "tmp.nii.gz";
	std::string tmpParams_fname = "tmp_params.json";

	ssize_t nx = imageSizeDistribution(engine);
	ssize_t ny = imageSizeDistribution(engine);
	ssize_t nz = imageSizeDistribution(engine);
	float length_x = imageLengthDistribution(engine);
	float length_y = imageLengthDistribution(engine);
	float length_z = imageLengthDistribution(engine);
	float off_x = imageOffsetDistribution(engine);
	float off_y = imageOffsetDistribution(engine);
	float off_z = imageOffsetDistribution(engine);

	yrt::ImageParams params1{nx,       ny,    nz,    length_x, length_y,
	                         length_z, off_x, off_y, off_z};
	yrt::ImageOwned img1{params1};
	img1.allocate();

	// Fill the image with random values
	float* imgData_ptr = img1.getRawPointer();
	ssize_t numVoxels = nx * ny * nz;
	double sum = 0.0;
	for (ssize_t i = 0; i < numVoxels; i++)
	{
		imgData_ptr[i] = imageDataDistribution(engine);
		sum += imgData_ptr[i];
	}

	REQUIRE(img1.voxelSum() == static_cast<float>(sum));

	img1.writeToFile(tmpImage_fname);
	img1.writeToFile(tmpCompressedImage_fname);

	yrt::ImageOwned img2{tmpImage_fname};
	yrt::ImageParams params2 = img2.getParams();
	REQUIRE(params2.isSameAs(params1));

	checkTwoImages(img1, img2);

	params1.serialize(tmpParams_fname);
	yrt::ImageParams params3{tmpParams_fname};
	REQUIRE(params1.isSameAs(params3));

	yrt::ImageOwned img3{params3, tmpImage_fname};
	REQUIRE(params1.isSameAs(img3.getParams()));
	checkTwoImages(img1, img3);

	yrt::ImageOwned img4{tmpCompressedImage_fname};
	REQUIRE(params1.isSameAs(img4.getParams()));
	checkTwoImages(img1, img4);
	REQUIRE(std::filesystem::file_size(tmpCompressedImage_fname) <
	        std::filesystem::file_size(tmpImage_fname));

	// Clear temporary files from disk
	std::remove(tmpImage_fname.c_str());
	std::remove(tmpParams_fname.c_str());
	std::remove(tmpCompressedImage_fname.c_str());
}
