/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/operators/OperatorProjector.hpp"

#include <pybind11/numpy.h>
#include "yrt-pet/utils/pybind11.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <utility>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_operatorprojector(py::module& m)
{
	auto c = py::class_<OperatorProjector, OperatorProjectorBase>(
	    m, "OperatorProjector");

	c.def(py::init<const ProjectorParams&, const BinIterator*,
	               const std::vector<Constraint*>&>(),
	      "proj_params"_a, "bin_iter"_a, "constraints"_a);
	c.def(py::init<const ProjectorParams&, const BinIterator*>(),
	      "proj_params"_a, "bin_iter"_a);

	c.def("initBinLoader", &OperatorProjector::initBinLoader, "constraints"_a);

	c.def(
	    "applyA",
	    [](OperatorProjector& self, const Image* img, ProjectionData* proj)
	    { self.applyA(img, proj); }, py::arg("img"), py::arg("proj"));
	c.def(
	    "applyAH",
	    [](OperatorProjector& self, const ProjectionData* proj, Image* img)
	    { self.applyAH(proj, img); }, py::arg("proj"), py::arg("img"));

	c.def("addTOF", &OperatorProjector::addTOF, "tof_width_ps"_a,
	      "tof_num_std"_a);
	c.def("addProjPSF", &OperatorProjector::addProjPSF, "proj_psf_fname"_a);

	c.def("getTOFHelper", &OperatorProjector::getTOFHelper);
	c.def("getProjectionPsfManager",
	      &OperatorProjector::getProjectionPsfManager);

	c.def("getProjectionPropertyTypes",
	      &OperatorProjector::getProjectionPropertyTypes);
	c.def("getBinLoader", &OperatorProjector::getBinLoader);
	c.def("getElementSize", &OperatorProjector::getElementSize);

	c.def("setUpdaterLRUpdateH",
	      [](OperatorProjector& self, bool updateH)
	      {
		      auto* updaterLR =
		          dynamic_cast<ProjectorUpdaterLR*>(self.getUpdater());
		      if (updaterLR == nullptr)
		      {
			      throw std::bad_cast();
		      }
		      updaterLR->setUpdateH(updateH);
	      });

	c.def("getUpdaterLRUpdateH",
	      [](OperatorProjector& self)
	      {
		      auto* updaterLR =
		          dynamic_cast<ProjectorUpdaterLR*>(self.getUpdater());
		      if (updaterLR == nullptr)
		      {
			      throw std::bad_cast();
		      }

		      return updaterLR->getUpdateH();
	      });

	c.def(
	    "setUpdaterLRHBasis",
	    [](OperatorProjector& self, py::buffer& np_data)
	    {
		    py::buffer_info buffer = np_data.request();
		    if (buffer.ndim != 2)
		    {
			    throw std::invalid_argument(
			        "The buffer given has to have 2 dimensions");
		    }
		    if (buffer.format != py::format_descriptor<float>::format())
		    {
			    throw std::invalid_argument(
			        "The buffer given has to have a float32 format");
		    }

		    auto* updaterLR =
		        dynamic_cast<ProjectorUpdaterLR*>(self.getUpdater());
		    if (updaterLR == nullptr)
		    {
			    throw py::cast_error(
			        "Projector needs to have a `ProjectorUpdaterLR`");
		    }

		    Array2DAlias<float> hBasis;
		    hBasis.bind(reinterpret_cast<float*>(buffer.ptr), buffer.shape[0],
		                buffer.shape[1]);
		    updaterLR->setHBasis(hBasis);
	    },
	    py::arg("numpy_data"));

	c.def(
	    "setUpdaterLRHBasisWrite",
	    [](OperatorProjector& self, py::buffer& np_data)
	    {
		    py::buffer_info buffer = np_data.request();
		    if (buffer.ndim != 2)
		    {
			    throw std::invalid_argument(
			        "The buffer given has to have 2 dimensions");
		    }
		    if (buffer.format != py::format_descriptor<float>::format())
		    {
			    throw std::invalid_argument(
			        "The buffer given has to have a float32 format");
		    }

		    auto* updaterLR =
		        dynamic_cast<ProjectorUpdaterLR*>(self.getUpdater());
		    if (updaterLR == nullptr)
		    {
			    throw py::cast_error(
			        "Projector needs to have a `ProjectorUpdaterLR`");
		    }

		    Array2DAlias<float> hBasis;
		    hBasis.bind(reinterpret_cast<float*>(buffer.ptr), buffer.shape[0],
		                buffer.shape[1]);
		    updaterLR->setHBasisWrite(hBasis);
	    },
	    py::arg("numpy_data"));


	c.def("getUpdaterLRHBasis",
	      [](OperatorProjector& self)
	      {
		      auto* updaterLR =
		          dynamic_cast<ProjectorUpdaterLR*>(self.getUpdater());
		      if (updaterLR == nullptr)
		      {
			      throw py::cast_error(
			          "Projector needs to have a `ProjectorUpdaterLR`");
		      }
		      auto H = updaterLR->getHBasis();
		      auto dims = H.getDims();
		      py::array_t<float> arr({dims[0], dims[1]});  // C-contiguous
		      std::memcpy(arr.mutable_data(),              // copy all at once
		                  H.getRawPointer(),
		                  static_cast<size_t>(dims[0] * dims[1]) *
		                      sizeof(float));
		      return arr;  // copy
	      });

	c.def("getUpdaterLRHBasisWrite",
	      [](OperatorProjector& self)
	      {
		      auto* updaterLR =
		          dynamic_cast<ProjectorUpdaterLR*>(self.getUpdater());
		      if (updaterLR == nullptr)
		      {
			      throw py::cast_error(
			          "Projector needs to have a `ProjectorUpdaterLR`");
		      }
		      auto H = updaterLR->getHBasisWrite();
		      const auto dims = H.getDims();
		      float sum = 0.f;
		      for (size_t d = 0; d < dims[0]; ++d)
		      {
			      for (size_t t = 0; t < dims[1]; ++t)
			      {
				      sum += H[d][t];
			      }
		      }
		      if (sum < EPS_FLT)
		      {
			      updaterLR->accumulateH();
		      }
		      py::array_t<float> arr({dims[0], dims[1]});  // C-contiguous
		      std::memcpy(arr.mutable_data(),              // copy all at once
		                  H.getRawPointer(),
		                  static_cast<size_t>(dims[0] * dims[1]) *
		                      sizeof(float));
		      return arr;  // copy
	      });

	c.def("getUpdaterLRHBasisWriteThread",
	      [](OperatorProjector& self)
	      {
		      auto* updaterLR =
		          dynamic_cast<ProjectorUpdaterLR*>(self.getUpdater());
		      if (updaterLR == nullptr)
		      {
			      throw py::cast_error(
			          "Projector needs to have a `ProjectorUpdaterLR`");
		      }
		      auto& H = updaterLR->getHBasisWriteThread();
		      ASSERT_MSG(H.getRawPointer(), "HBasisWriteThread is nullptr");
		      auto dims = H.getDims();
		      py::array_t<double> arr(
		          {dims[0], dims[1], dims[2]});  // C-contiguous
		      std::memcpy(arr.mutable_data(),    // copy all at once
		                  H.getRawPointer(),
		                  static_cast<size_t>(dims[0] * dims[1] * dims[2]) *
		                      sizeof(double));
		      return arr;  // copy
	      });
}
}  // namespace yrt
