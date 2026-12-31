/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/image/ImageParams.hpp"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

#include "nlohmann/json.hpp"

namespace py = pybind11;
using namespace pybind11::literals;
using json = nlohmann::json;

namespace yrt
{
void py_setup_imageparams(py::module& m)
{
	auto c = py::class_<ImageParams>(m, "ImageParams");
	c.def(py::init<>());
	c.def(py::init<ssize_t, ssize_t, ssize_t, float, float, float, float, float,
	               float, ssize_t>(),
	      "nx"_a, "ny"_a, "nz"_a, "length_x"_a, "length_y"_a, "length_z"_a,
	      "offset_x"_a = 0., "offset_y"_a = 0., "offset_z"_a = 0., "nt"_a = 1);
	// TODO: Add a constructor that would take as input a "py::kwargs". This
	//  would make it possible to create an image parameters without having to
	//  compute the length in all dimensions.
	c.def(py::init<std::string>());
	c.def(py::init<const ImageParams&>());
	c.def_static(
	    "fromParams",
	    static_cast<ImageParams (*)(ssize_t, ssize_t, ssize_t, float, float,
	                                float, float, float, float, ssize_t)>(
	        &ImageParams::fromParams),
	    "nx"_a, "ny"_a, "nz"_a, "vx"_a, "vy"_a, "vz"_a, "origin_x"_a,
	    "origin_y"_a, "origin_z"_a, "nt"_a = 1);
	c.def_static(
	    "fromParams",
	    static_cast<ImageParams (*)(ssize_t, ssize_t, ssize_t, float, float,
	                                float, ssize_t)>(&ImageParams::fromParams),
	    "nx"_a, "ny"_a, "nz"_a, "vx"_a, "vy"_a, "vz"_a, "nt"_a = 1);
	c.def_readwrite("nx", &ImageParams::nx);
	c.def_readwrite("ny", &ImageParams::ny);
	c.def_readwrite("nz", &ImageParams::nz);
	c.def_readwrite("nt", &ImageParams::nt);

	c.def_readwrite("length_x", &ImageParams::length_x);
	c.def_readwrite("length_y", &ImageParams::length_y);
	c.def_readwrite("length_z", &ImageParams::length_z);

	c.def_readwrite("off_x", &ImageParams::off_x);
	c.def_readwrite("off_y", &ImageParams::off_y);
	c.def_readwrite("off_z", &ImageParams::off_z);

	// Automatically populated fields
	c.def_readwrite("vx", &ImageParams::vx);
	c.def_readwrite("vy", &ImageParams::vy);
	c.def_readwrite("vz", &ImageParams::vz);
	c.def_readwrite("fov_radius", &ImageParams::fovRadius);

	c.def("setup", &ImageParams::setup);
	c.def("writeToFile", &ImageParams::writeToFile);
	c.def("toString", &ImageParams::toString);
	c.def("serialize", &ImageParams::serialize);
	c.def("deserialize", &ImageParams::deserialize);
	c.def("readFromFile", &ImageParams::readFromFile);
	c.def("getShape", [](const ImageParams& self)
	      { return py::make_tuple(self.nt, self.nz, self.ny, self.nx); });

	c.def("isSameAs", &ImageParams::isSameAs, "other"_a);
	c.def("isSameAsIgnoreFrames", &ImageParams::isSameAsIgnoreFrames,
	      "other"_a);
	c.def("isSameOffsetAs", &ImageParams::isSameOffsetAs, "other"_a);
	c.def("isSameLengthsAs", &ImageParams::isSameLengthsAs, "other"_a);
	c.def("isSameDimensionsAs", &ImageParams::isSameDimensionsAs, "other"_a);
	c.def("crop", &ImageParams::crop, "x0"_a, "x1"_a, "y0"_a, "y1"_a, "z0"_a,
	      "z1"_a);
	c.def("pad", &ImageParams::pad, "x0"_a, "x1"_a, "y0"_a, "y1"_a, "z0"_a,
	      "z1"_a);
	c.def("indexToPositionInZDimension",
	      &ImageParams::indexToPositionInDimension<0>, "index"_a);
	c.def("indexToPositionInYDimension",
	      &ImageParams::indexToPositionInDimension<1>, "index"_a);
	c.def("indexToPositionInXDimension",
	      &ImageParams::indexToPositionInDimension<2>, "index"_a);
	c.def("indexToPosition", &ImageParams::indexToPosition, "ix"_a, "iy"_a,
	      "iz"_a);
	c.def("getOrigin", &ImageParams::getOrigin);
	c.def("getOffset", &ImageParams::getOffset);

	c.def(py::pickle(
	    [](const ImageParams& g)
	    {
		    nlohmann::json geom_json;
		    g.writeToJSON(geom_json);
		    std::stringstream oss;
		    oss << geom_json;
		    return oss.str();
	    },
	    [](const std::string& s)
	    {
		    nlohmann::json geom_json;
		    geom_json = json::parse(s);
		    ImageParams g;
		    g.readFromJSON(geom_json);
		    return g;
	    }));
}
}  // namespace yrt
