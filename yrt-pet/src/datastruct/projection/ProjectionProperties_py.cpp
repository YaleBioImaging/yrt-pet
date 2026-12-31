/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/projection/ProjectionProperties.hpp"
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>

namespace yrt
{

void py_setup_projectionpropertytype(pybind11::module& m)
{
	pybind11::enum_<ProjectionPropertyType>(m, "ProjectionPropertyType")
	    .value("DET_ID", ProjectionPropertyType::DET_ID)
	    .value("TIMESTAMP", ProjectionPropertyType::TIMESTAMP)
	    .value("LOR", ProjectionPropertyType::LOR)
	    .value("DET_ORIENT", ProjectionPropertyType::DET_ORIENT)
	    .value("MEASUREMENT", ProjectionPropertyType::MEASUREMENT)
	    .value("TOF", ProjectionPropertyType::TOF)
	    .value("DYNAMIC_FRAME", ProjectionPropertyType::DYNAMIC_FRAME)
	    .value("SENSITIVITY", ProjectionPropertyType::SENSITIVITY)
	    .value("ATTENUATION", ProjectionPropertyType::ATTENUATION)
	    .value("ATTENUATION_PRECORRECTION",
	           ProjectionPropertyType::ATTENUATION_PRECORRECTION)
	    .value("SCATTER_ESTIMATE", ProjectionPropertyType::SCATTER_ESTIMATE)
	    .value("RANDOMS_ESTIMATE", ProjectionPropertyType::RANDOMS_ESTIMATE)
	    .export_values();
}
}  // namespace yrt
