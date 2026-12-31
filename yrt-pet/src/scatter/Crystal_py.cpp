/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/scatter/Crystal.hpp"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace yrt
{
void py_setup_crystal(py::module& m)
{
	py::enum_<scatter::CrystalMaterial>(m, "CrystalMaterial")
	    .value("LSO", scatter::CrystalMaterial::LSO)
	    .value("LYSO", scatter::CrystalMaterial::LYSO)
	    .export_values();
	m.def("getMuDet", &scatter::getMuDet);
	m.def("getCrystalMaterialFromName", &scatter::getCrystalMaterialFromName);
	m.def("getCrystal", &scatter::getCrystalMaterialFromName);  // alias
}
}  // namespace yrt
