/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/IO.hpp"

#include "yrt-pet/datastruct/projection/ProjectionData.hpp"
#include "yrt-pet/utils/Assert.hpp"
#include "yrt-pet/utils/Utilities.hpp"

#if BUILD_PYBIND11
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <tuple>
#include <vector>

namespace py = pybind11;
using namespace pybind11::literals;

namespace yrt
{
void py_setup_io(py::module& m)
{
	m.def("openProjectionData", &io::openProjectionData, "input_fname"_a,
	      "input_format"_a, "scanner"_a, "plugin_options"_a);
	m.def("getProjector", io::getProjector, "projector_name"_a);
	m.def("possibleFormats", io::possibleFormats);
	m.def(
	    "getPluginOptions",
	    []()
	    {
		    // Options of all the formats, as registered by the executables.
		    //  Returns a list of (format, option name, type) tuples.
		    const plugin::OptionsList allOptions =
		        plugin::PluginRegistry::instance().getAllOptions();
		    std::vector<std::tuple<std::string, std::string, std::string>> out;
		    for (const auto& [format, options] : allOptions)
		    {
			    for (const auto& [name, info] : options)
			    {
				    std::string typeName;
				    switch (std::get<1>(info))
				    {
				    case io::TypeOfArgument::STRING: typeName = "string"; break;
				    case io::TypeOfArgument::INT: typeName = "int"; break;
				    case io::TypeOfArgument::FLOAT: typeName = "float"; break;
				    case io::TypeOfArgument::BOOL: typeName = "bool"; break;
				    case io::TypeOfArgument::VECTOR_OF_STRINGS:
					    typeName = "vector_of_strings";
					    break;
				    default: typeName = "none"; break;
				    }
				    out.emplace_back(format, name, typeName);
			    }
		    }
		    return out;
	    },
	    "List the options of all the input format plugins, as (format, "
	    "option name, type) tuples");
}
}  // namespace yrt

#endif

namespace yrt
{
std::unique_ptr<ProjectionData> io::openProjectionData(
    const std::string& input_fname, const std::string& input_format,
    const Scanner& scanner, const OptionsResult& pluginOptions)
{
	const std::string format_upper = util::toUpper(input_format);
	return plugin::PluginRegistry::instance().create(
	    format_upper, scanner, input_fname, pluginOptions);
}

std::string io::possibleFormats(plugin::InputFormatsChoice choice)
{
	const std::vector<std::string> formats =
	    plugin::PluginRegistry::instance().getAllFormats(choice);
	std::string stringList;
	size_t i;
	for (i = 0; i < formats.size() - 1; ++i)
	{
		stringList += formats[i] + ", ";
	}
	stringList += "and " + formats[i] + ".";
	return stringList;
}

bool io::isFormatListMode(const std::string& format)
{
	ASSERT_MSG(!format.empty(), "No format specified");
	const std::string format_upper = util::toUpper(format);
	return plugin::PluginRegistry::instance().isFormatListMode(format_upper);
}

ProjectorType io::getProjector(const std::string& projectorName)
{
	const std::string projectorName_upper = util::toUpper(projectorName);

	// Projector type
	if (projectorName_upper == "S" || projectorName_upper == "SIDDON")
	{
		return ProjectorType::SIDDON;
	}
	if (projectorName_upper == "D" || projectorName_upper == "DD")
	{
		return ProjectorType::DD;
	}
	throw std::invalid_argument("Invalid Projector name \"" +
	                            projectorName_upper +
	                            "\", choices are Siddon (S), "
	                            "Distance-Driven (D)");
}
}  // namespace yrt