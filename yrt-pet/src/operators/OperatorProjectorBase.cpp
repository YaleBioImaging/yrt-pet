/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/operators/OperatorProjectorBase.hpp"
#include "yrt-pet/datastruct/projection/BinLoader.hpp"
#include "yrt-pet/datastruct/projection/ProjectionProperties.hpp"
#include "yrt-pet/utils/Globals.hpp"

namespace yrt
{

OperatorProjectorBase::OperatorProjectorBase(
    const ProjectorParams& pr_projParams, const BinIterator* pp_binIter)
    : scanner(pr_projParams.scanner),
      binIter(pp_binIter),
      m_projectorType(pr_projParams.projectorType),
      m_updaterType(pr_projParams.updaterType)
{
}

const Scanner& OperatorProjectorBase::getScanner() const
{
	return scanner;
}

const BinIterator* OperatorProjectorBase::getBinIter() const
{
	return binIter;
}

ProjectorType OperatorProjectorBase::getProjectorType() const
{
	return m_projectorType;
}

UpdaterType OperatorProjectorBase::getUpdaterType() const
{
	return m_updaterType;
}

void OperatorProjectorBase::setBinIter(const BinIterator* pp_binIter)
{
	binIter = pp_binIter;
}

}  // namespace yrt
