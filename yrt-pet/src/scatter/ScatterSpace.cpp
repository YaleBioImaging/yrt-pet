/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/scatter/ScatterSpace.hpp"

#include "yrt-pet/geometry/Constants.hpp"

#include <utility>

#define FORBID_INPUT_ERROR_MESSAGE                                             \
	"The scatter space should not be used to gather LORs using the scanner's " \
	"look-up table. The scatter space is meant to be used only for "           \
	"corrections."

#if BUILD_PYBIND11
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace py::literals;

namespace yrt
{
void py_setup_scatterspace(py::module& m)
{
	// ScatterSpaceIndex struct
	auto c_idx =
	    py::class_<ScatterSpace::ScatterSpaceIndex>(m, "ScatterSpaceIndex");
	c_idx.def(py::init<>());
	c_idx.def(py::init<size_t, size_t, size_t, size_t, size_t>(),
	          "tof_bin_idx"_a, "plane_idx1"_a, "angle_idx1"_a, "plane_idx2"_a,
	          "angle_idx2"_a);
	c_idx.def_readwrite("tofBin", &ScatterSpace::ScatterSpaceIndex::tofBin);
	c_idx.def_readwrite("planeIndex1",
	                    &ScatterSpace::ScatterSpaceIndex::planeIndex1);
	c_idx.def_readwrite("angleIndex1",
	                    &ScatterSpace::ScatterSpaceIndex::angleIndex1);
	c_idx.def_readwrite("planeIndex2",
	                    &ScatterSpace::ScatterSpaceIndex::planeIndex2);
	c_idx.def_readwrite("angleIndex2",
	                    &ScatterSpace::ScatterSpaceIndex::angleIndex2);
	c_idx.def("__repr__",
	          [](const ScatterSpace::ScatterSpaceIndex& self)
	          {
		          std::stringstream ss;
		          ss << "tof_bin_idx=\t" << self.tofBin << "\n";
		          ss << "plane_idx1=\t" << self.planeIndex1 << "\n";
		          ss << "angle_idx1=\t" << self.angleIndex1 << "\n";
		          ss << "plane_idx2=\t" << self.planeIndex2 << "\n";
		          ss << "angle_idx2=\t" << self.angleIndex2 << "\n";
		          return ss.str();
	          });

	// ScatterSpacePosition struct
	auto c_pos = py::class_<ScatterSpace::ScatterSpacePosition>(
	    m, "ScatterSpacePosition");
	c_pos.def(py::init<>());
	c_pos.def(py::init<float, float, float, float, float>(), "tof_ps"_a,
	          "plane_pos1"_a, "angle1"_a, "plane_pos2"_a, "angle2"_a);
	c_pos.def_readwrite("tof_ps", &ScatterSpace::ScatterSpacePosition::tof_ps);
	c_pos.def_readwrite("planePosition1",
	                    &ScatterSpace::ScatterSpacePosition::planePosition1);
	c_pos.def_readwrite("angle1", &ScatterSpace::ScatterSpacePosition::angle1);
	c_pos.def_readwrite("planePosition2",
	                    &ScatterSpace::ScatterSpacePosition::planePosition2);
	c_pos.def_readwrite("angle2", &ScatterSpace::ScatterSpacePosition::angle2);
	c_pos.def("__repr__",
	          [](const ScatterSpace::ScatterSpacePosition& self)
	          {
		          std::stringstream ss;
		          ss << "tof_ps=\t" << self.tof_ps << " ps\n";
		          ss << "plane_pos1=\t" << self.planePosition1 << " mm\n";
		          ss << "angle1=\t" << self.angle1 << " rad\n";
		          ss << "plane_pos2=\t" << self.planePosition2 << " mm\n";
		          ss << "angle2=\t" << self.angle2 << " rad\n";
		          return ss.str();
	          });

	// ScatterSpace class
	auto c = py::class_<ScatterSpace, Histogram>(m, "ScatterSpace",
	                                             py::buffer_protocol());
	c.def(py::init<const Scanner&, const std::string&>(), "scanner"_a,
	      "fname"_a);
	c.def(py::init<const Scanner&, size_t, size_t, size_t>(), "scanner"_a,
	      "num_tof_bins"_a, "num_planes"_a, "num_angles"_a);
	c.def("allocate", &ScatterSpace::allocate);
	c.def("isMemoryValid", &ScatterSpace::isMemoryValid);

	// I/O
	c.def("readFromFile", &ScatterSpace::readFromFile, "filename"_a);
	c.def("writeToFile", &ScatterSpace::writeToFile, "filename"_a);

	// Access methods
	c.def("getNearestNeighborIndex", &ScatterSpace::getNearestNeighborIndex,
	      "pos"_a);
	c.def("getNearestNeighborValue", &ScatterSpace::getNearestNeighborValue,
	      "pos"_a);
	c.def("getLinearInterpolationValue",
	      &ScatterSpace::getLinearInterpolationValue, "pos"_a);

	// Helpers
	c.def_static(
	    "computeCylindricalCoordinates",
	    [](const Line3D& lor)
	    {
		    // Compute cylindrical coordinates from two points
		    float planePos1, angle1, planePos2, angle2;
		    ScatterSpace::computeCylindricalCoordinates(lor, planePos1, angle1,
		                                                planePos2, angle2);

		    // Return as tuple
		    return py::make_tuple(planePos1, angle1, planePos2, angle2);
	    },
	    "lor"_a, "Compute cylindrical coordinates from an LOR");
	c.def("getVirtualDetectorPos", &ScatterSpace::getVirtualDetectorPos,
	      "plane_idx"_a, "angle_idx"_a,
	      "Get the coordinates of a detector in the virtual scanner used by "
	      "the scatter space using the corresponding plane and angle index");
	c.def("cylindricalCoordinatesToPoint",
	      &ScatterSpace::cylindricalCoordinatesToPoint, "plane_pos"_a,
	      "angle_pos"_a,
	      "Get the cartesian coordinates from the given cylindrical "
	      "coordinates (uses the member scanner radius)");
	c.def("lineFromCylindricalCoordinates",
	      &ScatterSpace::lineFromCylindricalCoordinates, "plane_pos1"_a,
	      "angle1"_a, "plane_pos2"_a, "angle2"_a,
	      "Gather an LOR from a pair of cylindrical coordinates (Using the "
	      "scanner radius)");

	// Getters
	c.def("getPosition", &ScatterSpace::getPosition, "idx"_a);
	c.def("getTOFAndLORFromIndex", &ScatterSpace::getTOFAndLORFromIndex,
	      "idx"_a);
	c.def("getLORFromIndex", &ScatterSpace::getLORFromIndex, "idx"_a);
	c.def("histogramBinToScatterSpacePosition",
	      &ScatterSpace::histogramBinToScatterSpacePosition, "histo_bin_id"_a);

	// Index <-> Position conversions
	c.def("getTOF_ps", &ScatterSpace::getTOF_ps, "tof_bin_idx"_a);
	c.def("getPlanePosition", &ScatterSpace::getPlanePosition, "plane_idx"_a);
	c.def("getAngle", &ScatterSpace::getAngle, "angle_idx"_a);
	c.def("getTOFBin", &ScatterSpace::getTOFBin, "tof_ps"_a);
	c.def("getPlaneIndex", &ScatterSpace::getPlaneIndex, "plane_pos"_a);
	c.def("getAngleIndex", &ScatterSpace::getAngleIndex, "angle"_a);

	// Get/Set values
	c.def("getValue",
	      static_cast<float (ScatterSpace::*)(
	          const ScatterSpace::ScatterSpaceIndex& idx) const>(
	          &ScatterSpace::getValue),
	      "idx"_a);
	c.def("getValue",
	      static_cast<float (ScatterSpace::*)(
	          size_t tofBin, size_t planeIndex1, size_t angleIndex1,
	          size_t planeIndex2, size_t angleIndex2) const>(
	          &ScatterSpace::getValue),
	      "tof_bin_idx"_a, "plane_idx1"_a, "angle_idx1"_a, "plane_idx2"_a,
	      "angle_idx2"_a);
	c.def("getValueFlat", &ScatterSpace::getValueFlat, "flat_idx"_a);
	c.def("setValue",
	      py::overload_cast<const ScatterSpace::ScatterSpaceIndex&, float>(
	          &ScatterSpace::setValue),
	      "idx"_a, "value"_a);
	c.def("setValue",
	      py::overload_cast<size_t, size_t, size_t, size_t, size_t, float>(
	          &ScatterSpace::setValue),
	      "tof_bin_idx"_a, "plane_idx1"_a, "angle_idx1"_a, "plane_idx2"_a,
	      "angle_idx2"_a, "value"_a);
	c.def("setValueFlat", &ScatterSpace::setValueFlat, "flat_idx"_a, "value"_a);
	c.def("incrementValue",
	      static_cast<void (ScatterSpace::*)(
	          const ScatterSpace::ScatterSpaceIndex& idx, float value)>(
	          &ScatterSpace::incrementValue),
	      "idx"_a, "value"_a);
	c.def("incrementValue",
	      static_cast<void (ScatterSpace::*)(
	          size_t tofBin, size_t planeIndex1, size_t angleIndex1,
	          size_t planeIndex2, size_t angleIndex2, float value)>(
	          &ScatterSpace::incrementValue),
	      "tof_bin_idx"_a, "plane_idx1"_a, "angle_idx1"_a, "plane_idx2"_a,
	      "angle_idx2"_a, "value"_a);
	c.def("incrementValueFlat", &ScatterSpace::incrementValueFlat, "flat_idx"_a,
	      "value"_a);
	c.def("scaleValues", &ScatterSpace::scaleValues, "scale"_a);
	c.def("fill", &ScatterSpace::fill, "value"_a);

	// Utility functions
	c.def("symmetrizeIfNeeded", &ScatterSpace::symmetrizeIfNeeded);
	c.def("fillNonDirectPlanes", &ScatterSpace::fillNonDirectPlanes,
	      "Populate the non-direct planes using the direct plane in between");
	c.def("clampTOF", &ScatterSpace::clampTOF, "tof_ps"_a);
	c.def("clampPlanePosition", &ScatterSpace::clampPlanePosition,
	      "plane_pos"_a);
	c.def_static("wrapAngle", &ScatterSpace::wrapAngle, "angle"_a);
	c.def("wrapAngleIndex", &ScatterSpace::wrapAngleIndex, "angle_idx"_a);

	// Size information
	c.def("getNumTOFBins", &ScatterSpace::getNumTOFBins);
	c.def("getNumPlanes", &ScatterSpace::getNumPlanes);
	c.def("getNumAngles", &ScatterSpace::getNumAngles);
	c.def("getSizeTotal", &ScatterSpace::getSizeTotal);
	c.def("unravelIndex", &ScatterSpace::unravelIndex, "flat_idx"_a);
	c.def("getFlatIdx", &ScatterSpace::getFlatIdx, "idx"_a);

	// Step sizes
	c.def("getTOFBinStep_ps", &ScatterSpace::getTOFBinStep_ps);
	c.def("getPlaneStep", &ScatterSpace::getPlaneStep);
	c.def("getAngleStep", &ScatterSpace::getAngleStep);

	c.def("getMinSampledPlanePosition",
	      &ScatterSpace::getMinSampledPlanePosition);
	c.def("getMaxSampledPlanePosition",
	      &ScatterSpace::getMaxSampledPlanePosition);
	c.def("getMinSampledAngle", &ScatterSpace::getMinSampledAngle);
	c.def("getMaxSampledAngle", &ScatterSpace::getMaxSampledAngle);

	// Scanner properties
	c.def("getAxialFOV", &ScatterSpace::getAxialFOV);
	c.def("getRadius", &ScatterSpace::getRadius);
	c.def("getDiameter", &ScatterSpace::getDiameter);
	c.def("getMaxTOF_ps", &ScatterSpace::getMaxTOF_ps);

	c.def_buffer(
	    [](ScatterSpace& self) -> py::buffer_info
	    {
		    auto& d = self.getData();
		    return py::buffer_info(d.getRawPointer(), sizeof(float),
		                           py::format_descriptor<float>::format(), 5,
		                           d.getDims(), d.getStrides());
	    });
}
}  // namespace yrt
#endif

namespace yrt
{

ScatterSpace::ScatterSpace(const Scanner& pr_scanner, const std::string& fname)
    : Histogram(pr_scanner), mp_values(nullptr)
{
	readFromFile(fname);

	const std::array<size_t, 5> dims = mp_values->getDims();

	m_numTOFBins = dims[0];
	m_numPlanes = dims[1];
	m_numAngles = dims[2];
	ASSERT_MSG(dims[1] == dims[3],
	           "The shape of the given scatter-space file"
	           "is incoherent. Are you sure this is a scatter-space file?");
	ASSERT_MSG(dims[2] == dims[4],
	           "The shape of the given scatter-space file"
	           "is incoherent. Are you sure this is a scatter-space file?");

	initStepSizes();
}

ScatterSpace::ScatterSpace(const Scanner& pr_scanner, size_t p_numTOFBins,
                           size_t p_numPlanes, size_t p_numAngles)
    : Histogram(pr_scanner),
      m_numTOFBins(p_numTOFBins),
      m_numPlanes(p_numPlanes),
      m_numAngles(p_numAngles)
{
	ASSERT_MSG(m_numTOFBins > 0, "Number of TOF bins must be non-null");
	ASSERT_MSG(m_numPlanes > 0, "Number of planes must be non-null");

	const std::string minAngleErrorMessage =
	    "Number of angles must be at least " + std::to_string(MinNumAngles);
	ASSERT_MSG(m_numAngles >= MinNumAngles, minAngleErrorMessage.c_str());

	initStepSizes();

	// Allocate the scatter space
	mp_values = std::make_unique<Array5DOwned<float>>();
}

void ScatterSpace::allocate()
{
	mp_values->allocate(m_numTOFBins, m_numPlanes, m_numAngles, m_numPlanes,
	                    m_numAngles);
	mp_values->fill(0.0f);
}

bool ScatterSpace::isMemoryValid() const
{
	return mp_values != nullptr && mp_values->getRawPointer() != nullptr;
}

void ScatterSpace::copyFrom(const ScatterSpace& other)
{
	const auto dims = mp_values->getDims();
	const auto otherdims = other.mp_values->getDims();

	ASSERT_MSG(dims[0] == otherdims[0], "Number of TOF bins mismatch");
	ASSERT_MSG(dims[1] == otherdims[1], "Number of plane1 bins mismatch");
	ASSERT_MSG(dims[2] == otherdims[2], "Number of angle1 bins mismatch");
	ASSERT_MSG(dims[3] == otherdims[3], "Number of plane2 bins mismatch");
	ASSERT_MSG(dims[4] == otherdims[4], "Number of angle2 bins mismatch");

	mp_values->copy(*other.mp_values);
}

void ScatterSpace::readFromFile(const std::string& fname)
{
	if (mp_values == nullptr)
	{
		mp_values = std::make_unique<Array5DOwned<float>>();
	}
	mp_values->readFromFile(fname);
}

void ScatterSpace::writeToFile(const std::string& fname) const
{
	mp_values->writeToFile(fname);
}

ScatterSpace::ScatterSpaceIndex
    ScatterSpace::getNearestNeighborIndex(const ScatterSpacePosition& pos) const
{
	return {getTOFBin(pos.tof_ps), getPlaneIndex(pos.planePosition1),
	        getAngleIndex(pos.angle1), getPlaneIndex(pos.planePosition2),
	        getAngleIndex(pos.angle2)};
}

float ScatterSpace::getNearestNeighborValue(
    const ScatterSpacePosition& pos) const
{
	return getValue(getNearestNeighborIndex(pos));
}

float ScatterSpace::getLinearInterpolationValue(
    const ScatterSpacePosition& pos) const
{
	// Clamp and wrap input
	const float clampedTOF = clampTOF(pos.tof_ps);
	const float clampedPlane1 = clampPlanePosition(pos.planePosition1);
	const float wrappedAngle1 = wrapAngle(pos.angle1);
	const float clampedPlane2 = clampPlanePosition(pos.planePosition2);
	const float wrappedAngle2 = wrapAngle(pos.angle2);

	// Get the logical indices but in float
	const float tofIndex_f = clampedTOF / m_TOFBinStep_ps - 0.5f;
	const float planeStart_f = -getAxialFOV() / 2.0f;
	const float plane1Index_f =
	    (clampedPlane1 - planeStart_f) / m_planeStep - 0.5f;
	const float angle1Index_f = wrappedAngle1 / m_angleStep - 0.5f;
	const float plane2Index_f =
	    (clampedPlane2 - planeStart_f) / m_planeStep - 0.5f;
	const float angle2Index_f = wrappedAngle2 / m_angleStep - 0.5f;

	// Logical indices but in signed int
	const int tofIndex = static_cast<int>(std::floor(tofIndex_f));
	const int plane1Index = static_cast<int>(std::floor(plane1Index_f));
	const int angle1Index = static_cast<int>(std::floor(angle1Index_f));
	const int plane2Index = static_cast<int>(std::floor(plane2Index_f));
	const int angle2Index = static_cast<int>(std::floor(angle2Index_f));

	// Fraction within the sample
	float tofFrac = tofIndex_f - tofIndex;
	float plane1Frac = plane1Index_f - plane1Index;
	const float angle1Frac = angle1Index_f - angle1Index;
	float plane2Frac = plane2Index_f - plane2Index;
	const float angle2Frac = angle2Index_f - angle2Index;

	// From the logical indices, gather the neighbor sample (in each dimension)
	const int tofIndex0 =
	    std::clamp(tofIndex, 0, static_cast<int>(m_numTOFBins) - 1);
	const int tofIndex1 =
	    std::clamp(tofIndex + 1, 0, static_cast<int>(m_numTOFBins) - 1);
	const int plane1Index0 =
	    std::clamp(plane1Index, 0, static_cast<int>(m_numPlanes) - 1);
	const int plane1Index1 =
	    std::clamp(plane1Index + 1, 0, static_cast<int>(m_numPlanes) - 1);
	const int plane2Index0 =
	    std::clamp(plane2Index, 0, static_cast<int>(m_numPlanes) - 1);
	const int plane2Index1 =
	    std::clamp(plane2Index + 1, 0, static_cast<int>(m_numPlanes) - 1);

	// Wrap angle indices and get the neighboring sample
	// Edge case:
	//  Might have to do a linear interpolation between the first angle sample
	//  and the last one
	const size_t angle1Index0 = wrapAngleIndex(angle1Index);
	const size_t angle1Index1 = wrapAngleIndex(angle1Index + 1);
	const size_t angle2Index0 = wrapAngleIndex(angle2Index);
	const size_t angle2Index1 = wrapAngleIndex(angle2Index + 1);

	// Edge case for boundaries (if the clamping happened)
	if (tofIndex0 == tofIndex1)
	{
		tofFrac = 0.0f;
	}
	if (plane1Index0 == plane1Index1)
	{
		plane1Frac = 0.0f;
	}
	if (plane2Index0 == plane2Index1)
	{
		plane2Frac = 0.0f;
	}

	// Precompute strides for each dimension
	const size_t tofStride =
	    m_numPlanes * m_numAngles * m_numPlanes * m_numAngles;
	const size_t plane1Stride = m_numAngles * m_numPlanes * m_numAngles;
	const size_t angle1Stride = m_numPlanes * m_numAngles;
	const size_t plane2Stride = m_numAngles;
	const size_t angle2Stride = 1;

	// Precompute weights for all 32 corners using a 5D tensor product
	float weights[32];
	size_t indices[32];

	int idx = 0;
	for (int t = 0; t < 2; ++t)
	{
		const float tofWeight = (t == 0) ? (1.0f - tofFrac) : tofFrac;
		const size_t tofIndex_ull = (t == 0) ? tofIndex0 : tofIndex1;

		for (int p1 = 0; p1 < 2; ++p1)
		{
			const float plane1Weight =
			    (p1 == 0) ? (1.0f - plane1Frac) : plane1Frac;
			const size_t plane1Index_ull =
			    (p1 == 0) ? plane1Index0 : plane1Index1;

			for (int a1 = 0; a1 < 2; ++a1)
			{
				const float angle1Weight =
				    (a1 == 0) ? (1.0f - angle1Frac) : angle1Frac;
				const size_t angle1Index_ull =
				    (a1 == 0) ? angle1Index0 : angle1Index1;

				for (int p2 = 0; p2 < 2; ++p2)
				{
					const float plane2Weight =
					    (p2 == 0) ? (1.0f - plane2Frac) : plane2Frac;
					const size_t plane2Index_ull =
					    (p2 == 0) ? plane2Index0 : plane2Index1;

					for (int a2 = 0; a2 < 2; ++a2)
					{
						const float angle2Weight =
						    (a2 == 0) ? (1.0f - angle2Frac) : angle2Frac;
						const size_t angle2Index_ull =
						    (a2 == 0) ? angle2Index0 : angle2Index1;

						// Compute linear index
						const size_t index = tofIndex_ull * tofStride +
						                     plane1Index_ull * plane1Stride +
						                     angle1Index_ull * angle1Stride +
						                     plane2Index_ull * plane2Stride +
						                     angle2Index_ull * angle2Stride;

						indices[idx] = index;
						weights[idx] = tofWeight * plane1Weight * angle1Weight *
						               plane2Weight * angle2Weight;
						idx++;
					}
				}
			}
		}
	}

	// Get the raw data pointer
	const float* data = mp_values->getRawPointer();

	// Sum weighted contributions
	float result = 0.0f;
	for (int i = 0; i < 32; ++i)
	{
		result += data[indices[i]] * weights[i];
	}

	return result;
}

void ScatterSpace::computeCylindricalCoordinates(const Line3D& lor,
                                                 float& planePosition1,
                                                 float& angle1,
                                                 float& planePosition2,
                                                 float& angle2)
{
	// Plane position is simply the Z coordinates of the LOR
	planePosition1 = lor.point1.z;
	planePosition2 = lor.point2.z;

	// Angle is atan2(y, x) wrapped to [0, 2pi[
	angle1 = std::atan2(lor.point1.y, lor.point1.x);
	angle2 = std::atan2(lor.point2.y, lor.point2.x);
	angle1 = wrapAngle(angle1);
	angle2 = wrapAngle(angle2);
}

Vector3D ScatterSpace::getVirtualDetectorPos(size_t planeIndex,
                                             size_t angleIndex) const
{
	const float planePosition = getPlanePosition(planeIndex);
	const float angle = getAngle(angleIndex);

	return cylindricalCoordinatesToPoint(planePosition, angle);
}

Vector3D ScatterSpace::cylindricalCoordinatesToPoint(float planePosition,
                                                     float angle) const
{
	Vector3D point;
	const float radius = getRadius();

	point.x = std::cos(angle) * radius;
	point.y = std::sin(angle) * radius;
	point.z = planePosition;
	return point;
}

Line3D ScatterSpace::lineFromCylindricalCoordinates(float planePosition1,
                                                    float angle1,
                                                    float planePosition2,
                                                    float angle2) const
{
	Line3D lor;

	lor.point1 = cylindricalCoordinatesToPoint(planePosition1, angle1);
	lor.point2 = cylindricalCoordinatesToPoint(planePosition2, angle2);
	return lor;
}

ScatterSpace::ScatterSpacePosition
    ScatterSpace::getPosition(const ScatterSpaceIndex& idx) const
{
	const float tof_ps = getTOF_ps(idx.tofBin);
	const float planePosition1 = getPlanePosition(idx.planeIndex1);
	const float planePosition2 = getPlanePosition(idx.planeIndex2);
	const float angle1 = getAngle(idx.angleIndex1);
	const float angle2 = getAngle(idx.angleIndex2);
	return {tof_ps, planePosition1, angle1, planePosition2, angle2};
}

std::tuple<float, Line3D>
    ScatterSpace::getTOFAndLORFromIndex(const ScatterSpaceIndex& idx) const
{
	const ScatterSpacePosition pos = getPosition(idx);
	return {pos.tof_ps,
	        lineFromCylindricalCoordinates(pos.planePosition1, pos.angle1,
	                                       pos.planePosition2, pos.angle2)};
}

Line3D ScatterSpace::getLORFromIndex(const ScatterSpaceIndex& idx) const
{
	const ScatterSpacePosition pos = getPosition(idx);
	return lineFromCylindricalCoordinates(pos.planePosition1, pos.angle1,
	                                      pos.planePosition2, pos.angle2);
}

ScatterSpace::ScatterSpacePosition
    ScatterSpace::histogramBinToScatterSpacePosition(
        const histo_bin_t& histoBinId) const
{
	det_id_t d1, d2;
	float tof_ps = 0.0f;

	if (std::holds_alternative<det_pair_t>(histoBinId))
	{
		const auto detPair = std::get<det_pair_t>(histoBinId);
		d1 = detPair.d1;
		d2 = detPair.d2;
	}
	else if (std::holds_alternative<det_pair_tof_t>(histoBinId))
	{
		const auto detPairTOF = std::get<det_pair_tof_t>(histoBinId);
		d1 = detPairTOF.d1;
		d2 = detPairTOF.d2;
		tof_ps = detPairTOF.tof_ps;

		// The TOF axis of the scatter space only covers positive values.
		//  The TOF kernel places the event at "L/2 + tof_mm" from detector 1,
		//  so (d1, d2, tof) and (d2, d1, -tof) describe the same event. Both
		//  orderings are stored in the scatter space, so negative TOF values
		//  are mapped to the swapped detector pair.
		if (tof_ps < 0.0f)
		{
			std::swap(d1, d2);
			tof_ps = -tof_ps;
		}
	}
	else
	{
		throw std::runtime_error("Unsupported histogram bin type");
	}

	// Gather the LOR for the scanner's LUT
	const Vector3D p1 = mr_scanner.getDetectorPos(d1);
	const Vector3D p2 = mr_scanner.getDetectorPos(d2);
	const auto lor = Line3D{p1, p2};

	ScatterSpacePosition pos{};

	// Convert the LOR to a pair of cylindrical coordinates
	computeCylindricalCoordinates(lor, pos.planePosition1, pos.angle1,
	                              pos.planePosition2, pos.angle2);

	pos.tof_ps = tof_ps;

	return pos;
}

float ScatterSpace::getTOF_ps(size_t TOFBin) const
{
	return m_TOFBinStep_ps * (static_cast<float>(TOFBin) + 0.5f);
}

float ScatterSpace::getPlanePosition(size_t planeIndex) const
{
	return getMinSampledPlanePosition() +
	       m_planeStep * static_cast<float>(planeIndex);
}

float ScatterSpace::getAngle(size_t angleIndex) const
{
	return getMinSampledAngle() + m_angleStep * static_cast<float>(angleIndex);
}

size_t ScatterSpace::getTOFBin(float tof_ps) const
{
	// This function assumes that tof_ps is between 0 and getMaxTOF_ps()
	const float clampedTOF_ps = clampTOF(tof_ps);
	const float tofBin_flt = clampedTOF_ps / m_TOFBinStep_ps - 0.5f;
	return static_cast<size_t>(std::round(tofBin_flt));
}

size_t ScatterSpace::getPlaneIndex(float planePosition) const
{
	const float clampedPlanePosition = clampPlanePosition(planePosition);
	const float startingPlane = -getAxialFOV() / 2.0f;
	const float planeIndex_flt =
	    (clampedPlanePosition - startingPlane) / m_planeStep - 0.5f;
	return static_cast<size_t>(std::round(planeIndex_flt));
}

size_t ScatterSpace::getAngleIndex(float angle) const
{
	const float wrappedAngle = wrapAngle(angle);
	const float angleIndex_flt = wrappedAngle / m_angleStep - 0.5f;
	return static_cast<size_t>(std::round(angleIndex_flt));
}

float ScatterSpace::getValue(const ScatterSpaceIndex& idx) const
{
	return getValue(idx.tofBin, idx.planeIndex1, idx.angleIndex1,
	                idx.planeIndex2, idx.angleIndex2);
}

float ScatterSpace::getValue(size_t tofBin, size_t planeIndex1,
                             size_t angleIndex1, size_t planeIndex2,
                             size_t angleIndex2) const
{
	return mp_values->get(
	    {tofBin, planeIndex1, angleIndex1, planeIndex2, angleIndex2});
}

float ScatterSpace::getValueFlat(size_t flatIdx) const
{
	return mp_values->getFlat(flatIdx);
}

void ScatterSpace::setValue(const ScatterSpaceIndex& idx, float value)
{
	setValue(idx.tofBin, idx.planeIndex1, idx.angleIndex1, idx.planeIndex2,
	         idx.angleIndex2, value);
}

void ScatterSpace::setValue(size_t tofBin, size_t planeIndex1,
                            size_t angleIndex1, size_t planeIndex2,
                            size_t angleIndex2, float value)
{
	mp_values->set({tofBin, planeIndex1, angleIndex1, planeIndex2, angleIndex2},
	               value);
}

void ScatterSpace::setValueFlat(size_t flatIdx, float value)
{
	mp_values->setFlat(flatIdx, value);
}

void ScatterSpace::incrementValue(const ScatterSpaceIndex& idx, float value)
{
	incrementValue(idx.tofBin, idx.planeIndex1, idx.angleIndex1,
	               idx.planeIndex2, idx.angleIndex2, value);
}

void ScatterSpace::incrementValueAtomic(const ScatterSpaceIndex& idx,
                                        float value)
{
	const size_t flatIdx = getFlatIdx(idx);
	float* raw_ptr = mp_values->getRawPointer();
	std::atomic_ref<float> atomic_elem(raw_ptr[flatIdx]);
	atomic_elem += value;
}

void ScatterSpace::incrementValue(size_t tofBin, size_t planeIndex1,
                                  size_t angleIndex1, size_t planeIndex2,
                                  size_t angleIndex2, float value)
{
	mp_values->increment(
	    {tofBin, planeIndex1, angleIndex1, planeIndex2, angleIndex2}, value);
}

void ScatterSpace::incrementValueFlat(size_t flatIdx, float value)
{
	mp_values->incrementFlat(flatIdx, value);
}

void ScatterSpace::scaleValues(float scale)
{
	float* valuesPtr = mp_values->getRawPointer();
	const size_t sizeTotal = getSizeTotal();

	util::parallelForChunked(
	    sizeTotal, globals::getNumThreads(),
	    [valuesPtr, scale](size_t flatIdx, unsigned int /*threadId*/)
	    { valuesPtr[flatIdx] *= scale; });
}

void ScatterSpace::fill(float value)
{
	mp_values->fill(value);
}

void ScatterSpace::fillNonDirectPlanes()
{
	util::parallelForChunked(
	    getSizeTotal(), globals::getNumThreads(),
	    [this](size_t flatIdx, unsigned int /*threadId*/)
	    {
		    const auto idx = unravelIndex(flatIdx);
		    const size_t p1 = idx.planeIndex1;
		    const size_t p2 = idx.planeIndex2;
		    if (p1 != p2)
		    {
			    const size_t avg = (p1 + p2) / 2;
			    if ((p1 + p2) % 2 == 0)
			    {
				    const float val = getValue(idx.tofBin, avg, idx.angleIndex1,
				                               avg, idx.angleIndex2);
				    setValueFlat(flatIdx, val);
			    }
			    else
			    {
				    const size_t high = avg + 1;
				    const float vLow = getValue(
				        idx.tofBin, avg, idx.angleIndex1, avg, idx.angleIndex2);
				    const float vHigh =
				        getValue(idx.tofBin, high, idx.angleIndex1, high,
				                 idx.angleIndex2);
				    const float val = (vLow + vHigh) * 0.5f;
				    setValueFlat(flatIdx, val);
			    }
		    }
	    });
}

void ScatterSpace::symmetrizeIfNeeded()
{
	// Here, make it so that for all elements of this scatter space,
	//  the value at (tof, (a1,z1), (a2,z2)) is the same as for
	//  (tof, (a2,z2), (a1,z1)) (only relevant when m_numTOFBins==1)
	if (m_numTOFBins == 1)
	{
		util::parallelForChunked(
		    m_numPlanes, globals::getNumThreads(),
		    [this](size_t planeIndex1, unsigned int /*threadId*/)
		    {
			    for (size_t angleIndex1 = 0; angleIndex1 < m_numAngles;
			         ++angleIndex1)
			    {
				    for (size_t planeIndex2 = 0; planeIndex2 < m_numPlanes;
				         ++planeIndex2)
				    {
					    for (size_t angleIndex2 = 0; angleIndex2 < m_numAngles;
					         ++angleIndex2)
					    {
						    const float d1d2Value =
						        getValue(0, planeIndex1, angleIndex1,
						                 planeIndex2, angleIndex2);
						    const float d2d1Value =
						        getValue(0, planeIndex2, angleIndex2,
						                 planeIndex1, angleIndex1);
						    if (d1d2Value != d2d1Value)
						    {
							    setValue(0, planeIndex1, angleIndex1,
							             planeIndex2, angleIndex2,
							             std::max(d1d2Value, d2d1Value));
						    }
					    }
				    }
			    }
		    });
	}
}

float ScatterSpace::clampTOF(float tof_ps) const
{
	const float halfTOFBinStep_ps = getTOFBinStep_ps() / 2;
	const float maxTOFSample = getMaxTOF_ps() - halfTOFBinStep_ps;
	const float minTOFSample = halfTOFBinStep_ps;  // ps
	return std::clamp(tof_ps, minTOFSample, maxTOFSample);
}

float ScatterSpace::clampPlanePosition(float planePosition) const
{
	const float maxPlanePosition = getAxialFOV() / 2 - getPlaneStep() / 2;
	const float minPlanePosition = -maxPlanePosition;
	return std::clamp(planePosition, minPlanePosition, maxPlanePosition);
}

float ScatterSpace::wrapAngle(float angle)
{
	// Wrap to [0, 2pi[
	angle = std::fmod(angle, TWOPI_FLT);
	if (angle < 0)
	{
		angle += TWOPI_FLT;
	}
	return angle;
}

size_t ScatterSpace::wrapAngleIndex(int angleIndex) const
{
	const int numAngles_int = static_cast<int>(m_numAngles);

	// In case we get a negative angleIndex
	if (angleIndex < 0)
	{
		angleIndex += numAngles_int;
	}

	return static_cast<size_t>(angleIndex % numAngles_int);
}

size_t ScatterSpace::getNumTOFBins() const
{
	return m_numTOFBins;
}

size_t ScatterSpace::getNumPlanes() const
{
	return m_numPlanes;
}

size_t ScatterSpace::getNumAngles() const
{
	return m_numAngles;
}

size_t ScatterSpace::getSizeTotal() const
{
	return mp_values->getSizeTotal();
}

ScatterSpace::ScatterSpaceIndex ScatterSpace::unravelIndex(size_t flatIdx) const
{
	const auto indices = mp_values->unravelIdx(flatIdx);
	return {indices[0], indices[1], indices[2], indices[3], indices[4]};
}

size_t ScatterSpace::getFlatIdx(const ScatterSpaceIndex& idx) const
{
	return mp_values->getFlatIdx({idx.tofBin, idx.planeIndex1, idx.angleIndex1,
	                              idx.planeIndex2, idx.angleIndex2});
}

float ScatterSpace::getTOFBinStep_ps() const
{
	return m_TOFBinStep_ps;
}

float ScatterSpace::getPlaneStep() const
{
	return m_planeStep;
}

float ScatterSpace::getAngleStep() const
{
	return m_angleStep;
}

float ScatterSpace::getMinSampledPlanePosition() const
{
	return -getAxialFOV() / 2.0f + getPlaneStep() / 2.0f;
}

float ScatterSpace::getMaxSampledPlanePosition() const
{
	return getAxialFOV() / 2.0f - getPlaneStep() / 2.0f;
}

float ScatterSpace::getMinSampledAngle() const
{
	return 0.0f + m_angleStep / 2.0f;
}

float ScatterSpace::getMaxSampledAngle() const
{
	return TWOPI_FLT - m_angleStep / 2.0f;
}

float ScatterSpace::getAxialFOV() const
{
	return mr_scanner.axialFOV;
}

float ScatterSpace::getRadius() const
{
	return mr_scanner.scannerRadius;
}

float ScatterSpace::getDiameter() const
{
	return getRadius() * 2;
}

float ScatterSpace::getMaxTOF_ps() const
{
	return getDiameter() / SPEED_OF_LIGHT_MM_PS_FLT;
}

size_t ScatterSpace::count() const
{
	return mp_values->getSizeTotal();
}

float ScatterSpace::getProjectionValue(bin_t id) const
{
	return mp_values->getFlat(id);
}

void ScatterSpace::setProjectionValue(bin_t id, float val)
{
	mp_values->setFlat(id, val);
}

void ScatterSpace::clearProjections(float value)
{
	fill(value);
}

float ScatterSpace::getProjectionValueFromHistogramBin(
    histo_bin_t histoBinId) const
{
	const ScatterSpacePosition pos =
	    histogramBinToScatterSpacePosition(histoBinId);
	// Do linear interpolation on the scatter-space value and return
	return getLinearInterpolationValue(pos);
}

det_id_t ScatterSpace::getDetector1(bin_t /*id*/) const
{
	throw std::runtime_error(FORBID_INPUT_ERROR_MESSAGE);
}

det_id_t ScatterSpace::getDetector2(bin_t /*id*/) const
{
	throw std::runtime_error(FORBID_INPUT_ERROR_MESSAGE);
}

det_pair_t ScatterSpace::getDetectorPair(bin_t /*id*/) const
{
	throw std::runtime_error(FORBID_INPUT_ERROR_MESSAGE);
}

bool ScatterSpace::hasArbitraryLORs() const
{
	return true;
}

Line3D ScatterSpace::getArbitraryLOR(bin_t id) const
{
	const auto idx = unravelIndex(id);
	return getLORFromIndex(idx);
}

std::unique_ptr<BinIterator> ScatterSpace::getBinIter(int numSubsets,
                                                      int idxSubset) const
{
	ASSERT_MSG(idxSubset < numSubsets,
	           "The subset index has to be smaller than the number of subsets");
	ASSERT_MSG(idxSubset == 0 && numSubsets == 1,
	           "Multiple subsets are not supported in sparse histograms");

	return std::make_unique<BinIteratorChronological>(numSubsets, count(),
	                                                  idxSubset);
}

void ScatterSpace::initStepSizes()
{
	m_TOFBinStep_ps = getMaxTOF_ps() / static_cast<float>(m_numTOFBins);
	m_angleStep = TWOPI_FLT / static_cast<float>(m_numAngles);
	m_planeStep = getAxialFOV() / static_cast<float>(m_numPlanes);
}

std::unique_ptr<ProjectionData>
    ScatterSpace::create(const Scanner& scanner, const std::string& filename,
                         const io::OptionsResult& options)
{
	(void)options;  // No use for extra options
	return std::make_unique<ScatterSpace>(scanner, filename);
}

plugin::OptionsListPerPlugin ScatterSpace::getOptions()
{
	// No extra options
	return {};
}

REGISTER_PROJDATA_PLUGIN("SCS", ScatterSpace, ScatterSpace::create,
                         ScatterSpace::getOptions)

}  // namespace yrt
