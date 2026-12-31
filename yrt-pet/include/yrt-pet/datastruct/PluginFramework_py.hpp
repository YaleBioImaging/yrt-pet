/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#pragma once

// Note: Deliberately kept separate from PluginFramework.hpp (and its
//  PluginRegistry class), which must stay pybind11-free. PluginRegistry is a
//  header-only singleton shared across translation units that may or may not
//  define BUILD_PYBIND11 (e.g. plugin sources registering with
//  REGISTER_PROJDATA_PLUGIN are compiled into the core library without it).
//  Making its layout depend on that macro is an ODR violation: whichever
//  translation unit's copy of PluginRegistry::instance() wins at link time
//  determines the actual size of the singleton, so pybind11-aware code
//  calling into a member that only exists in the "other" layout corrupts
//  memory instead of failing to compile. This registry is therefore fully
//  standalone and always has the same layout, regardless of BUILD_PYBIND11.

#include <functional>
#include <string>

#include <pybind11/pybind11.h>

namespace yrt::plugin
{

using Pybind11ModuleAdder = std::function<void(pybind11::module&)>;

// Registers a pybind11 submodule adder for a given plugin format name.
bool registerPybind11Module(const std::string& formatName,
                            const Pybind11ModuleAdder& moduleAdder);

// Invokes every registered pybind11 module adder, each creating its own
//  submodule of 'm'.
void addAllPybind11Modules(pybind11::module& m);

}  // namespace yrt::plugin

#define REGISTER_PROJDATA_PYBIND11(formatName, className, moduleAdderFunc)   \
	namespace AddedPlugins                                                   \
	{                                                                        \
	struct className##Pybind11Register                                       \
	{                                                                        \
		className##Pybind11Register()                                        \
		{                                                                    \
			yrt::plugin::registerPybind11Module(formatName, moduleAdderFunc); \
		}                                                                    \
	};                                                                       \
	static className##Pybind11Register global_##className##Pybind11Register; \
	}
