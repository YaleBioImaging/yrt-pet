/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/datastruct/PluginFramework_py.hpp"

#include "yrt-pet/utils/pybind11.hpp"
#include <cstdio>
#include <unordered_map>

namespace yrt::plugin
{

namespace
{
std::unordered_map<std::string, Pybind11ModuleAdder>& getRegistry()
{
	static std::unordered_map<std::string, Pybind11ModuleAdder> registry;
	return registry;
}
}  // namespace

bool registerPybind11Module(const std::string& formatName,
                            const Pybind11ModuleAdder& moduleAdder)
{
	getRegistry()[formatName] = moduleAdder;
	return true;
}

void addAllPybind11Modules(pybind11::module& m)
{
	for (const auto& [formatName, moduleAdder] : getRegistry())
	{
		auto sub = m.def_submodule(formatName.c_str());
		moduleAdder(sub);
	}
}

}  // namespace yrt::plugin
