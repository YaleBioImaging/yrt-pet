/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#pragma once

#include "yrt-pet/datastruct/ArgumentDefinition.hpp"
#include "yrt-pet/datastruct/projection/ProjectionData.hpp"
#include "yrt-pet/datastruct/scanner/Scanner.hpp"
#include "yrt-pet/utils/Utilities.hpp"

#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace yrt
{

class Scanner;
class ProjectionData;

namespace plugin
{

enum class InputFormatsChoice
{
	ALL,
	ONLYLISTMODES,
	ONLYHISTOGRAMS
};

// Help string, Whether it's bool value (false: no, true: yes)
using OptionInfo = std::tuple<std::string, io::TypeOfArgument>;
// Option name, Option info
using OptionPerPlugin = std::pair<std::string, OptionInfo>;
// Each format will have a list of options
using OptionsListPerPlugin = std::vector<OptionPerPlugin>;
// Key: format name, value: List of options
using OptionsList = std::unordered_map<std::string, OptionsListPerPlugin>;

using ProjectionDataFactory = std::function<std::unique_ptr<ProjectionData>(
    const Scanner&, const std::string&, const io::OptionsResult&)>;
using OptionsAdder = std::function<OptionsListPerPlugin()>;

#pragma GCC visibility push(hidden)

class PluginRegistry
{
public:
	static PluginRegistry& instance()
	{
		static PluginRegistry instance;
		return instance;
	}

	bool registerFormat(const std::string& formatName,
	                    const ProjectionDataFactory& factory,
	                    const OptionsAdder& optionsAdder, bool isListMode)
	{
		m_factoriesMap[formatName] = factory;
		m_optionsAddersMap[formatName] = optionsAdder;
		m_isListModeMap[formatName] = isListMode;
		return true;
	}

	bool isFormatListMode(const std::string& formatName) const
	{
		const auto it = m_isListModeMap.find(formatName);
		if (it != m_isListModeMap.end())
		{
			return it->second;
		}
		throw std::invalid_argument("Unknown format: " + formatName);
	}

	std::vector<std::string>
	    getAllFormats(InputFormatsChoice choice = InputFormatsChoice::ALL) const
	{
		std::vector<std::string> keys;
		keys.reserve(m_factoriesMap.size());
		for (const auto& pair : m_factoriesMap)
		{
			if (choice == InputFormatsChoice::ALL ||
			    (choice == InputFormatsChoice::ONLYLISTMODES &&
			     m_isListModeMap.at(pair.first)) ||
			    (choice == InputFormatsChoice::ONLYHISTOGRAMS &&
			     !m_isListModeMap.at(pair.first)))
			{
				keys.push_back(pair.first);
			}
		}
		return keys;
	}

	std::unique_ptr<ProjectionData> create(const std::string& formatName,
	                                       const Scanner& scanner,
	                                       const std::string& filename,
	                                       const io::OptionsResult& args) const
	{
		const auto it = m_factoriesMap.find(formatName);
		if (it != m_factoriesMap.end())
		{
			return it->second(scanner, filename, args);
		}
		throw std::invalid_argument("Unknown format: " + formatName);
	}

	OptionsList
	    getAllOptions(InputFormatsChoice choice = InputFormatsChoice::ALL) const
	{
		OptionsList options;
		for (const auto& pair : m_optionsAddersMap)
		{
			if (choice == InputFormatsChoice::ALL ||
			    (choice == InputFormatsChoice::ONLYLISTMODES &&
			     m_isListModeMap.at(pair.first)) ||
			    (choice == InputFormatsChoice::ONLYHISTOGRAMS &&
			     !m_isListModeMap.at(pair.first)))
			{
				options[pair.first] = pair.second();
			}
		}
		return options;
	}

private:
	std::unordered_map<std::string, ProjectionDataFactory> m_factoriesMap;
	std::unordered_map<std::string, OptionsAdder> m_optionsAddersMap;
	std::unordered_map<std::string, bool> m_isListModeMap;
	PluginRegistry() = default;
};
#pragma GCC visibility pop

}  // namespace plugin

#define REGISTER_PROJDATA_PLUGIN(formatName, className, factoryFunc,       \
                                 optionsAdder)                             \
	namespace AddedPlugins                                                 \
	{                                                                      \
	struct className##Register                                             \
	{                                                                      \
		className##Register()                                              \
		{                                                                  \
			plugin::PluginRegistry::instance().registerFormat(             \
			    yrt::util::toUpper(formatName), factoryFunc, optionsAdder, \
			    className::IsListMode());                                  \
		}                                                                  \
	};                                                                     \
	static className##Register global_##className##Register;               \
	}

}  // namespace yrt
