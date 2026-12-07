/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/scanner/Scanner.hpp"

#include "yrt-pet/datastruct/scanner/DetCoord.hpp"
#include "yrt-pet/datastruct/scanner/DetRegular.hpp"
#include "yrt-pet/datastruct/scanner/DetectorSetup.hpp"
#include "yrt-pet/geometry/Constants.hpp"
#include "yrt-pet/utils/Assert.hpp"
#include "yrt-pet/utils/JSONUtils.hpp"
#include "yrt-pet/utils/Tools.hpp"

#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

#if BUILD_PYBIND11
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <utility>

namespace py = pybind11;
using namespace py::literals;

namespace yrt
{
void py_setup_scanner(pybind11::module& m)
{
	auto c = py::class_<Scanner>(m, "Scanner");
	c.def_property_readonly_static("SCANNER_FILE_VERSION", [](py::object)
	                               { return Scanner::SCANNER_FILE_VERSION; });

	c.def(py::init<std::string, float, float, float, float, float, size_t,
	               size_t, size_t, size_t, size_t, size_t>(),
	      "scanner_name"_a, "axial_fov"_a, "crystal_size_z"_a,
	      "crystal_size_trans"_a, "crystal_depth"_a, "scanner_radius"_a,
	      "dets_per_ring"_a, "num_rings"_a, "num_doi"_a, "max_ring_diff"_a,
	      "min_ang_diff"_a, "dets_per_block"_a,
	      "Create a scanner while using the parameters to generate a regular "
	      "structure. The structure can still later be overridden by a LUT");
	c.def(py::init<const std::string&>(), "fname"_a,
	      "Create a scanner using a given JSON file");
	c.def("getNumDets", &Scanner::getNumDets);
	c.def("getExpectedNumDets", &Scanner::getExpectedNumDets);
	c.def("getDetectorPos", &Scanner::getDetectorPos, "det_id"_a);
	c.def("getDetectorOrient", &Scanner::getDetectorOrient, "det_id"_a);
	c.def("isDetectorAllowed", &Scanner::isDetectorAllowed, "det_id"_a);
	c.def("isValid", &Scanner::isValid);
	c.def("hasMask", &Scanner::hasMask);
	c.def("addMask", static_cast<void (Scanner::*)(const DetectorMask&)>(
	                     &Scanner::addMask));
	c.def("addMask", static_cast<void (Scanner::*)(const std::string&)>(
	                     &Scanner::addMask));
	c.def_readwrite("scannerName", &Scanner::scannerName);
	c.def_readwrite("axialFOV", &Scanner::axialFOV);
	c.def_readwrite("crystalSize_z", &Scanner::crystalSize_z);
	c.def_readwrite("crystalSize_trans", &Scanner::crystalSize_trans);
	c.def_readwrite("crystalDepth", &Scanner::crystalDepth);
	c.def_readwrite("scannerRadius", &Scanner::scannerRadius);
	c.def_readwrite("energyResolution", &Scanner::energyResolution);
	c.def_readwrite("energyLLD", &Scanner::energyLLD);
	c.def_readwrite("detsPerRing", &Scanner::detsPerRing);
	c.def_readwrite("numRings", &Scanner::numRings);
	c.def_readwrite("numDOI", &Scanner::numDOI);
	c.def_readwrite("maxRingDiff", &Scanner::maxRingDiff);
	c.def_readwrite("minAngDiff", &Scanner::minAngDiff);
	c.def_readwrite("detsPerBlock", &Scanner::detsPerBlock);
	c.def(
	    "createLUT",
	    [](const Scanner& self)
	    {
		    ASSERT_MSG(self.getNumDets() > 0, "The scanner LUT is empty");
		    const auto lut = std::make_unique<Array2DOwned<float>>();
		    self.createLUT(*lut.get());
		    const size_t shape[2]{self.getNumDets(), 6};
		    auto lut_array = py::array_t<float>(
		        shape, std::move(lut.get())->getRawPointer());
		    return lut_array;
	    },
	    "Package the scanner LUT in a numpy array");
	c.def("readFromFile", &Scanner::readFromFile, "fname"_a);
	c.def("readFromString", &Scanner::readFromString, "json_string"_a);
	c.def("writeToFile", &Scanner::writeToFile, "fname"_a,
	      "Write the scanner definition file and its LUT (same name with the "
	      "\".lut\" extension)");
	c.def(pybind11::pickle([](const Scanner& s) { return s.getScannerPath(); },
	                       [](const std::string& fname)
	                       {
		                       std::unique_ptr<Scanner> s =
		                           std::make_unique<Scanner>(fname);
		                       return s;
	                       }));
	c.def("setDetectorSetup",
	      [](Scanner& s, const std::shared_ptr<DetectorSetup>& detCoords)
	      { s.setDetectorSetup(detCoords); });
	c.def("getDetectorSetup", &Scanner::getDetectorSetup);
}
}  // namespace yrt
#endif

namespace yrt
{

Scanner::Scanner(std::string pr_scannerName, float p_axialFOV,
                 float p_crystalSize_z, float p_crystalSize_trans,
                 float p_crystalDepth, float p_scannerRadius,
                 size_t p_detsPerRing, size_t p_numRings, size_t p_numDOI,
                 size_t p_maxRingDiff, size_t p_minAngDiff,
                 size_t p_detsPerBlock)
    : scannerName(std::move(pr_scannerName)),
      axialFOV(p_axialFOV),
      crystalSize_z(p_crystalSize_z),
      crystalSize_trans(p_crystalSize_trans),
      crystalDepth(p_crystalDepth),
      scannerRadius(p_scannerRadius),
      energyResolution(0.15),
      energyLLD(400),
      detsPerRing(p_detsPerRing),
      numRings(p_numRings),
      numDOI(p_numDOI),
      maxRingDiff(p_maxRingDiff),
      minAngDiff(p_minAngDiff),
      detsPerBlock(p_detsPerBlock)
{
	// Give it a regular LUT by default
	mp_detectors = std::make_shared<DetRegular>(this);
	reinterpret_cast<DetRegular*>(mp_detectors.get())->generateLUT();
}

Scanner::Scanner(const std::string& p_definitionFile)
{
	readFromFile(p_definitionFile);
}

size_t Scanner::getNumDets() const
{
	ASSERT(mp_detectors != nullptr);
	return mp_detectors->getNumDets();
}

size_t Scanner::getExpectedNumDets() const
{
	return numDOI * numRings * detsPerRing;
}

Vector3D Scanner::getDetectorPos(det_id_t id) const
{
	return mp_detectors->getPos(id);
}

Vector3D Scanner::getDetectorOrient(det_id_t id) const
{
	return mp_detectors->getOrient(id);
}

std::shared_ptr<DetectorSetup> Scanner::getDetectorSetup() const
{
	return mp_detectors;
}

bool Scanner::isValid() const
{
	return mp_detectors != nullptr;
}

bool Scanner::isDetectorAllowed(det_id_t det) const
{
	return mp_detectors->isDetectorAllowed(det);
}

bool Scanner::hasMask() const
{
	return mp_detectors->hasMask();
}

void Scanner::collectConstraints(
    std::vector<std::unique_ptr<Constraint>>& constraints) const
{
	if (hasMask())
	{
		constraints.emplace_back(
		    std::make_unique<ConstraintDetectorMask>(this));
	}
}

void Scanner::addMask(const std::string& mask_fname)
{
	mp_detectors->addMask(mask_fname);
}

void Scanner::addMask(const DetectorMask& mask)
{
	mp_detectors->addMask(mask);
}

void Scanner::createLUT(Array2DOwned<float>& lut) const
{
	lut.allocate(this->getNumDets(), 6);
	for (size_t i = 0; i < this->getNumDets(); i++)
	{
		const Vector3D pos = mp_detectors->getPos(i);
		const Vector3D orient = mp_detectors->getOrient(i);
		lut[i][0] = pos.x;
		lut[i][1] = pos.y;
		lut[i][2] = pos.z;
		lut[i][3] = orient.x;
		lut[i][4] = orient.y;
		lut[i][5] = orient.z;
	}
}

void Scanner::setDetectorSetup(
    const std::shared_ptr<DetectorSetup>& pp_detectors)
{
	if (pp_detectors->getNumDets() != getExpectedNumDets())
		throw std::runtime_error(
		    "The number of detectors given by the LUT does not match "
		    "the scanner's characteristics. Namely, num_doi * num_rings * "
		    "dets_per_ring does not equal the size of the LUT");
	mp_detectors = pp_detectors;
}

void Scanner::readFromString(const std::string& fileContents)
{
	json j;
	try
	{
		j = json::parse(fileContents);
	}
	catch (json::exception& e)
	{
		throw std::invalid_argument("Error in Scanner JSON file parsing");
	}

	float scannerFileVersion = 0.0;
	util::getParam<float>(&j, &scannerFileVersion, "VERSION", 0.0, true,
	                      "Missing VERSION in scanner definition file");

	util::getParam<std::string>(
	    &j, &scannerName, "scannerName", "", true,
	    "Missing scanner name in scanner definition file");

	std::string detCoord;
	const bool isDetCoordGiven =
	    util::getParam<std::string>(&j, &detCoord, "detCoord", "", false);

	std::string detMask;
	const bool isDetMaskGiven =
	    util::getParam<std::string>(&j, &detMask, "detMask", "", false);

	util::getParam<float>(
	    &j, &axialFOV, "axialFOV", 0.0, true,
	    "Missing Axial Field Of View value in scanner definition file");
	util::getParam<float>(
	    &j, &crystalSize_trans, "crystalSize_trans", 0.0, true,
	    "Missing transaxial crystal size in scanner definition file");
	util::getParam<float>(
	    &j, &crystalSize_z, "crystalSize_z", 0.0, true,
	    "Missing z-axis crystal size in scanner definition file");

	// Optional values for Scatter estimation only
	float collimatorRadius = -1.0f;  // Legacy argument. To be ignored
	util::getParam<float>(&j, &collimatorRadius, "collimatorRadius", -1.0,
	                      false);
	if (collimatorRadius != -1.0f)
	{
		std::cout << "Note: The \'collimatorRadius\' parameter is no longer "
		             "used."
		          << std::endl;
	}

	util::getParam<float>(&j, &energyResolution, {"energyResolution", "fwhm"},
	                      -1.0, false);
	util::getParam<float>(&j, &energyLLD, "energyLLD", -1.0, false);

	util::getParam<float>(&j, &crystalDepth, "crystalDepth", 0.0, true,
	                      "Missing crystal depth in scanner definition file");
	util::getParam<float>(&j, &scannerRadius, "scannerRadius", 0.0, true,
	                      "Missing scanner radius in scanner definition file");
	util::getParam<size_t>(&j, &detsPerRing, {"dets_per_ring", "detsPerRing"},
	                       0, true);
	util::getParam<size_t>(&j, &numRings, {"num_rings", "numRings"}, 0, true);
	util::getParam<size_t>(&j, &numDOI, {"num_doi", "numDOI"}, 0, true);
	util::getParam<size_t>(&j, &maxRingDiff, {"max_ring_diff", "maxRingDiff"},
	                       0, true);
	util::getParam<size_t>(&j, &minAngDiff, {"min_ang_diff", "minAngDiff"}, 1,
	                       true);
	util::getParam<size_t>(&j, &detsPerBlock,
	                       {"dets_per_block", "detsPerBlock"}, 1, false);

	// Check for errors
	if (scannerFileVersion > SCANNER_FILE_VERSION + EPS_FLT)
	{
		throw std::invalid_argument("Scanner JSON version too recent, the "
		                            "current version is " +
		                            std::to_string(SCANNER_FILE_VERSION));
	}

	// Get detector mask
	fs::path detMask_path = "";
	if (isDetMaskGiven)
	{
		detMask_path = m_scannerPath.parent_path() / fs::path(detMask);
	}

	// Join paths for DetCoord
	if (isDetCoordGiven)
	{
		const fs::path detCoord_path =
		    m_scannerPath.parent_path() / fs::path(detCoord);
		mp_detectors = std::make_shared<DetCoordOwned>(detCoord_path.string(),
		                                               detMask_path.string());
		if (mp_detectors->getNumDets() != getExpectedNumDets())
			throw std::runtime_error(
			    "The number of detectors given by the LUT file does not match "
			    "the scanner's characteristics. Namely, (num_doi * num_rings * "
			    "dets_per_ring) does not equal the size of the LUT");
	}
	else
	{
		mp_detectors = std::make_shared<DetRegular>(this);
		reinterpret_cast<DetRegular*>(mp_detectors.get())->generateLUT();
		if (isDetMaskGiven)
		{
			ASSERT(!detMask_path.empty());  // Sanity check
			mp_detectors->addMask(detMask_path);
		}
	}

	ASSERT_MSG(
	    maxRingDiff < numRings,
	    "Maximum Ring difference has to be lower than the number of rings");

	ASSERT_MSG(minAngDiff > 0, "Minimum angle difference has to be non-zero");
}

void Scanner::writeToFile(const std::string& p_definitionFile) const
{
	const fs::path jsonPath{p_definitionFile};
	const fs::path lutPath{util::replaceExtension(p_definitionFile, "lut")};

	// LUT
	Array2DOwned<float> lut;
	createLUT(lut);
	std::ofstream lutFile(lutPath.string(), std::ios::binary | std::ios::out);
	if (!lutFile.is_open())
	{
		throw std::runtime_error("Error in opening of file " +
		                         lutPath.string());
	}
	lutFile.write(reinterpret_cast<const char*>(lut.getRawPointer()),
	              lut.getSizeTotal() * sizeof(float));
	lutFile.close();

	// Definition file (floats written with their significant digits only)
	const auto toDouble = [](float f)
	{
		std::ostringstream oss;
		oss << std::setprecision(std::numeric_limits<float>::digits10 + 1) << f;
		return std::stod(oss.str());
	};
	json j;
	j["VERSION"] = toDouble(SCANNER_FILE_VERSION);
	j["scannerName"] = scannerName;
	j["detCoord"] = lutPath.filename().string();
	j["axialFOV"] = toDouble(axialFOV);
	j["crystalSize_z"] = toDouble(crystalSize_z);
	j["crystalSize_trans"] = toDouble(crystalSize_trans);
	j["crystalDepth"] = toDouble(crystalDepth);
	j["scannerRadius"] = toDouble(scannerRadius);
	if (collimatorRadius >= 0.0f)
	{
		j["collimatorRadius"] = toDouble(collimatorRadius);
	}
	if (fwhm >= 0.0f)
	{
		j["fwhm"] = toDouble(fwhm);
	}
	if (energyLLD >= 0.0f)
	{
		j["energyLLD"] = toDouble(energyLLD);
	}
	j["dets_per_ring"] = detsPerRing;
	j["num_rings"] = numRings;
	j["num_doi"] = numDOI;
	j["max_ring_diff"] = maxRingDiff;
	j["min_ang_diff"] = minAngDiff;
	j["dets_per_block"] = detsPerBlock;

	std::ofstream jsonFile(jsonPath.string());
	if (!jsonFile.is_open())
	{
		throw std::runtime_error("Error in opening of file " +
		                         jsonPath.string());
	}
	jsonFile << std::setw(4) << j << std::endl;
}

std::string Scanner::getScannerPath() const
{
	return m_scannerPath.string();
}

void Scanner::readFromFile(const std::string& p_definitionFile)
{
	m_scannerPath = fs::path(p_definitionFile);
	if (!(fs::exists(m_scannerPath)))
	{
		throw std::invalid_argument(
		    "The scanner definition file given does not exist");
	}

	std::ifstream i(m_scannerPath.string());
	auto ss = std::ostringstream{};
	ss << i.rdbuf();
	std::string fileContents = ss.str();
	readFromString(fileContents);
}

}  // namespace yrt
