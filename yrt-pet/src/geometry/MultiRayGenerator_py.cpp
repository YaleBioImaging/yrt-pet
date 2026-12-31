/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/geometry/MultiRayGenerator.hpp"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace yrt
{
void py_setup_multiraygenerator(pybind11::module& m)
{
	auto c = pybind11::class_<MultiRayGenerator>(m, "MultiRayGenerator");
	c.def(pybind11::init<float, float, float, bool, bool>(),
	      pybind11::arg("thickness_z_i"), pybind11::arg("thickness_trans_i"),
	      pybind11::arg("depth_i"),
	      pybind11::arg("is_parallel") = MultiRayGenerator::USE_PARALLEL_LINES,
	      pybind11::arg("has_depth") = MultiRayGenerator::USE_DEPTH);
	c.def("setupGenerator", &MultiRayGenerator::setupGenerator);
	c.def("getRandomLine", &MultiRayGenerator::getRandomLine);
}
}  // namespace yrt
