/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/projection/ProjectionListDevice.cuh"

#include "yrt-pet/datastruct/projection/Histogram.hpp"

#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{

void py_setup_projectionlistdevice(py::module& m)
{
	auto c = py::class_<ProjectionListDevice, ProjectionList>(
	    m, "ProjectionListDevice");
	c.def(
	    "prepareBatchLORs",
	    [](ProjectionListDevice& self, size_t subsetId, size_t batchId)
	    { self.prepareBatchLORs(subsetId, batchId, {nullptr, true}); },
	    "Load the LORs of a specific batch in a specific subset", "subset_id"_a,
	    "batch_id"_a);

	c.def("loadProjValuesFromReference", [](ProjectionListDeviceOwned& self)
	      { self.loadProjValuesFromReference({nullptr, true}); });
	c.def(
	    "loadProjValuesFromHost",
	    [](ProjectionListDevice& self, const ProjectionData* src)
	    {
		    const Histogram* srcAsHisto = dynamic_cast<const Histogram*>(src);
		    if (srcAsHisto == nullptr)
		    {
			    // Use the one from non-histograms
			    self.loadProjValuesFromHost(src, {nullptr, true});
		    }
		    else
		    {
			    std::cout << "Warning: loadProjValuesFromHost using a "
			                 "histogram input is deprecated, use "
			                 "loadProjValuesFromHostHistogram"
			              << std::endl;
		    }
	    },
	    "src"_a,
	    "Load the projection values of the given \'src\' ProjectionData object "
	    "into the projection values buffer.");
	c.def(
	    "loadProjValuesFromHostRandoms",
	    [](ProjectionListDevice& self, const ProjectionData* src)
	    { self.loadProjValuesFromHostRandoms(src, {nullptr, true}); }, "src"_a,
	    "Load the randoms estimates of the given \'src\' ProjectionData object "
	    "into the projection values buffer.");
	c.def(
	    "loadProjValuesFromHostHistogram",
	    [](ProjectionListDevice& self, const Histogram* histo)
	    { self.loadProjValuesFromHostHistogram(histo, {nullptr, true}); },
	    "src_histo"_a,
	    "Load the projection values of the given \'src_histo\' Histogram "
	    "object into the projection values buffer. If the reference is a "
	    "list-mode, this function will gather the values from the histogram "
	    "using the histogram bin of each event");

	c.def(
	    "transferProjValuesToHost",
	    [](const ProjectionListDevice& self, ProjectionData* dest)
	    { self.transferProjValuesToHost(dest, nullptr); }, "dest"_a,
	    "Transfer the currently-loaded batch of projection values to a "
	    "host-side projection-space buffer 'dest'");

	c.def("getLoadedBatchSize", &ProjectionListDevice::getLoadedBatchSize);
	c.def("getLoadedBatchId", &ProjectionListDevice::getLoadedBatchId);
	c.def("getLoadedSubsetId", &ProjectionListDevice::getLoadedSubsetId);
	c.def("getNumBatches", &ProjectionListDevice::getNumBatches, "subset_id"_a);
	c.def("getMemoryUsagePerEvent",
	      &ProjectionListDevice::getMemoryUsagePerEvent);
	c.def("areLORsGathered", &ProjectionListDevice::areLORsGathered);

	auto c_owned = py::class_<ProjectionListDeviceOwned, ProjectionListDevice>(
	    m, "ProjectionListDeviceOwned");
	// Constructor without constraints
	c_owned.def(
	    py::init(
	        [](const Scanner& pr_scanner, const ProjectionData* pp_reference,
	           const std::set<ProjectionPropertyType>& properties,
	           size_t memAvailable, int num_OSEM_subsets)
	        {
		        std::vector<Constraint*> noConstraints = {};
		        return std::make_unique<ProjectionListDeviceOwned>(
		            pr_scanner, pp_reference, noConstraints, properties,
		            memAvailable, num_OSEM_subsets);
	        }),
	    "Create a ProjectionListDeviceOwned. This constructor will initialize "
	    "its own LORsDevice, use the reference to create a bin iterator for "
	    "every subset, and compute its own batch setups",
	    "scanner"_a, "reference"_a, "properties"_a, "mem_available"_a,
	    "num_OSEM_subsets"_a = 1);
	c_owned.def(
	    py::init<const ProjectionListDevice*>(),
	    "Create a ProjectionListDeviceOwned. This constructor will share the "
	    "given LORsDevice (instead of initializing its own), use the given "
	    "list of bin iterators, and compute its own batch setups",
	    "orig"_a);
	c_owned.def("allocateForProjValuesIfNeeded",
	            [](ProjectionListDeviceOwned& self)
	            { self.allocateForProjValuesIfNeeded({nullptr, true}); });

	auto c_alias = py::class_<ProjectionListDeviceAlias, ProjectionListDevice>(
	    m, "ProjectionListDeviceAlias");
	c_alias.def(
	    py::init(
	        [](const Scanner& pr_scanner, const ProjectionData* pp_reference,
	           const std::set<ProjectionPropertyType>& properties,
	           size_t memAvailable, int num_OSEM_subsets)
	        {
		        std::vector<Constraint*> noConstraints = {};
		        return std::make_unique<ProjectionListDeviceAlias>(
		            pr_scanner, pp_reference, noConstraints, properties,
		            memAvailable, num_OSEM_subsets);
	        }),
	    "Create a ProjectionListDeviceAlias. This constructor will initialize "
	    "its own LORsDevice, use the reference to create a bin iterator for "
	    "every subset, and compute its own batch setups",
	    "scanner"_a, "reference"_a, "properties"_a, "mem_available"_a,
	    "num_OSEM_subsets"_a = 1);
	c_alias.def(
	    py::init<const ProjectionListDevice*>(),
	    "Create a ProjectionListDeviceAlias. This constructor will share the "
	    "given LORsDevice (instead of initializing its own), use the given "
	    "list of bin iterators, and compute its own batch setups",
	    "orig"_a);
	c_alias.def("getProjValuesDevicePointer",
	            &ProjectionListDeviceAlias::getProjValuesDevicePointerInULL);
	c_alias.def("setProjValuesDevicePointer",
	            static_cast<void (ProjectionListDeviceAlias::*)(size_t)>(
	                &ProjectionListDeviceAlias::setProjValuesDevicePointer),
	            "Set a device address for the projection values array. For "
	            "usage with PyTorch, use \'myArray.data_ptr()\'",
	            "data_ptr"_a);
	c_alias.def("isDevicePointerSet",
	            &ProjectionListDeviceAlias::isDevicePointerSet,
	            "Returns true if the device pointer is not null");
}

}  // namespace yrt
