/*
 * This file is subject to the terms and conditions defined in
 * file 'LICENSE.txt', which is part of this source code package.
 */

#include "yrt-pet/operators/ProjectorParams.hpp"

#include "yrt-pet/datastruct/IO.hpp"

namespace yrt
{

ProjectorParams::ProjectorParams(const Scanner& pr_scanner)
    : scanner(pr_scanner),
      projectorType(ProjectorType::SIDDON),
      projPsf_fname(""),
      numRays(1),
      updaterType(UpdaterType::DEFAULT4D),
      updateH(false),
      m_tofWidth_ps(0.f),
      m_tofNumStd(0)
{
}

ProjectorParams::ProjectorParams(const ProjectorParams& other)
    : scanner(other.scanner),
      projectorType(other.projectorType),
      projPsf_fname(other.projPsf_fname),
      numRays(other.numRays),
      updaterType(other.updaterType),
      updateH(other.updateH),
      projPropertyTypesExtra(other.projPropertyTypesExtra),
      m_tofWidth_ps(other.m_tofWidth_ps),
      m_tofNumStd(other.m_tofNumStd)
{
	HBasis.bind(other.HBasis);
}

void ProjectorParams::setProjector(const std::string& projectorName)
{
	const ProjectorType projType = io::getProjector(projectorName);
	setProjector(projType);
}

void ProjectorParams::setProjector(ProjectorType projType)
{
	projectorType = projType;
}

void ProjectorParams::addTOF(float tofWidth_ps, int tofNumStd)
{
	m_tofWidth_ps = tofWidth_ps;
	m_tofNumStd = tofNumStd;
	projPropertyTypesExtra.insert(ProjectionPropertyType::TOF);
}

void ProjectorParams::removeTOF()
{
	m_tofWidth_ps = 0.0f;
	m_tofNumStd = 0;
	projPropertyTypesExtra.erase(ProjectionPropertyType::TOF);
}

float ProjectorParams::getTOFWidth_ps() const
{
	return m_tofWidth_ps;
}

int ProjectorParams::getTOFNumStd() const
{
	return m_tofNumStd;
}

bool ProjectorParams::hasTOF() const
{
	return m_tofWidth_ps > 0.f;
}

void ProjectorParams::bindHBasis(float* HBasis_ptr, size_t rank, size_t T)
{
	HBasis.bind(HBasis_ptr, rank, T);
}

Array2DBase<float>& ProjectorParams::getHBasis()
{
	return HBasis;
}

}  // namespace yrt
