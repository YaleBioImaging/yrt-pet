/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/geometry/TransformUtils.hpp"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_transformutils(pybind11::module& m)
{
	m.def("fromRotationAndTranslationVectors",
	      &util::fromRotationAndTranslationVectors, "rotation"_a,
	      "translation"_a);
}
}  // namespace yrt
