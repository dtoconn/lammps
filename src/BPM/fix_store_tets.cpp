/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#include "fix_store_tets.h"

#include "atom.h"
#include "domain.h"
#include "error.h"
#include "memory.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

using namespace LAMMPS_NS;
using namespace FixConst;

/* ---------------------------------------------------------------------- */

FixStoreTets::FixStoreTets(LAMMPS *_lmp, int narg, char **arg) :
    Fix(_lmp, narg, arg), nelem(nullptr), elem(nullptr)
{
  if (igroup != 0) error->all(FLERR, 1, "Fix store/tets must use group all");

  local_output = 0;
  int iarg = 3;
  while (iarg < narg) {
    if (strcmp(arg[iarg], "local") == 0) {
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "fix store/tets local", error);
      local_output = utils::logical(FLERR, arg[iarg + 1], false, lmp);
      iarg += 2;
    } else {
      error->all(FLERR, iarg, "Unknown fix store/tets keyword {}", arg[iarg]);
    }
  }

  nother = domain->dimension;
  restart_peratom = 1;
  create_attribute = 1;
  maxexchange_dynamic = 1;

  if (local_output) {
    local_flag = 1;
    size_local_cols = nother + 1;
    size_local_rows = 0;
    local_freq = 1;
  }
  maxlocal = 0;

  maxper = 1;
  nmax = 0;
  grow_arrays(atom->nmax);
  atom->add_callback(Atom::GROW);
  atom->add_callback(Atom::RESTART);
  maxexchange = 1 + maxper * nother;
}

/* ---------------------------------------------------------------------- */

FixStoreTets::~FixStoreTets()
{
  atom->delete_callback(id, Atom::GROW);
  atom->delete_callback(id, Atom::RESTART);
  memory->destroy(nelem);
  memory->destroy(elem);
  memory->destroy(array_local);
}

/* ---------------------------------------------------------------------- */

int FixStoreTets::setmask()
{
  int mask = 0;
  if (local_output) mask |= POST_NEIGHBOR | MIN_POST_NEIGHBOR;
  return mask;
}

/* ----------------------------------------------------------------------
   make the capacity the same on all processors (it may have grown locally
   when elements arrived with migrating atoms or from a restart file)
------------------------------------------------------------------------- */

void FixStoreTets::init()
{
  int maxall;
  MPI_Allreduce(&maxper, &maxall, 1, MPI_INT, MPI_MAX, world);
  set_capacity(maxall);
}

/* ---------------------------------------------------------------------- */

void FixStoreTets::setup_post_neighbor()
{ update_local(); }

void FixStoreTets::post_neighbor()
{ update_local(); }

void FixStoreTets::min_post_neighbor()
{ update_local(); }

/* ----------------------------------------------------------------------
   local array: one row per element with the IDs of all its atoms, owned by
   the processor that owns the element's lowest atom ID
------------------------------------------------------------------------- */

void FixStoreTets::update_local()
{
  if (!local_output) return;

  tagint *tag = atom->tag;
  const int nlocal = atom->nlocal;

  int n = 0;
  for (int i = 0; i < nlocal; i++)
    for (int k = 0; k < nelem[i]; k++)
      if (tag[i] < elem[i][k * nother]) n++;

  if (n > maxlocal) {
    maxlocal = n;
    memory->destroy(array_local);
    memory->create(array_local, maxlocal, nother + 1, "store/tets:array_local");
  }

  n = 0;
  for (int i = 0; i < nlocal; i++) {
    for (int k = 0; k < nelem[i]; k++) {
      const tagint *e = &elem[i][k * nother];
      if (tag[i] >= e[0]) continue;
      array_local[n][0] = tag[i];
      for (int v = 0; v < nother; v++) array_local[n][v + 1] = e[v];
      n++;
    }
  }
  size_local_rows = n;
}

/* ----------------------------------------------------------------------
   set the capacity (elements per atom), keeping the elements of the local
   atoms, which must fit; rows beyond the local atoms hold no data
------------------------------------------------------------------------- */

void FixStoreTets::set_capacity(int newmax)
{
  if (newmax == maxper) return;

  const int nlocal = atom->nlocal;
  tagint **newelem;
  memory->create(newelem, MAX(1, nmax), newmax * nother, "store/tets:elem");
  for (int i = 0; i < nmax; i++) {
    if (i >= nlocal)
      nelem[i] = 0;
    else if (nelem[i] > 0)
      memcpy(newelem[i], elem[i], sizeof(tagint) * nelem[i] * nother);
  }
  memory->destroy(elem);
  elem = newelem;
  maxper = newmax;
  maxexchange = 1 + maxper * nother;
}

/* ---------------------------------------------------------------------- */

void FixStoreTets::add(int i, const tagint *others)
{
  if (nelem[i] >= maxper) set_capacity(MAX(2 * maxper, nelem[i] + 1));
  tagint *e = &elem[i][nelem[i] * nother];
  for (int v = 0; v < nother; v++) e[v] = others[v];
  std::sort(e, e + nother);
  nelem[i]++;
}

/* ----------------------------------------------------------------------
   sort the elements of each local atom and remove duplicates, so that the
   stored data does not depend on the number of processors; then set the
   capacity on all processors to the largest number of elements of any atom
------------------------------------------------------------------------- */

void FixStoreTets::finalize()
{
  std::vector<std::array<tagint, 3>> list;
  int nlargest = 1;
  for (int i = 0; i < atom->nlocal; i++) {
    list.clear();
    for (int k = 0; k < nelem[i]; k++) {
      std::array<tagint, 3> e = {0, 0, 0};
      for (int v = 0; v < nother; v++) e[v] = elem[i][k * nother + v];
      list.push_back(e);
    }
    std::sort(list.begin(), list.end());
    list.erase(std::unique(list.begin(), list.end()), list.end());
    nelem[i] = (int) list.size();
    nlargest = MAX(nlargest, nelem[i]);
    for (int k = 0; k < nelem[i]; k++)
      for (int v = 0; v < nother; v++) elem[i][k * nother + v] = list[k][v];
  }

  // add() doubles the capacity, so it can be up to twice the size needed

  int nlargest_all;
  MPI_Allreduce(&nlargest, &nlargest_all, 1, MPI_INT, MPI_MAX, world);
  set_capacity(nlargest_all);
}

/* ----------------------------------------------------------------------
   global number of elements (each is stored by nother+1 atoms)
------------------------------------------------------------------------- */

bigint FixStoreTets::count()
{
  bigint n = 0, nall;
  for (int i = 0; i < atom->nlocal; i++) n += nelem[i];
  MPI_Allreduce(&n, &nall, 1, MPI_LMP_BIGINT, MPI_SUM, world);
  return nall / (nother + 1);
}

/* ---------------------------------------------------------------------- */

void FixStoreTets::grow_arrays(int nmax_new)
{
  memory->grow(nelem, nmax_new, "store/tets:nelem");
  memory->grow(elem, nmax_new, maxper * nother, "store/tets:elem");
  for (int i = nmax; i < nmax_new; i++) nelem[i] = 0;
  nmax = nmax_new;
}

/* ---------------------------------------------------------------------- */

void FixStoreTets::copy_arrays(int i, int j, int /*delflag*/)
{
  nelem[j] = nelem[i];
  if (nelem[i] > 0) memcpy(elem[j], elem[i], sizeof(tagint) * nelem[i] * nother);
}

/* ---------------------------------------------------------------------- */

void FixStoreTets::set_arrays(int i)
{ nelem[i] = 0; }

/* ---------------------------------------------------------------------- */

int FixStoreTets::pack_exchange(int i, double *buf)
{
  int m = 0;
  buf[m++] = nelem[i];
  const int n = nelem[i] * nother;
  for (int k = 0; k < n; k++) buf[m++] = ubuf(elem[i][k]).d;
  return m;
}

/* ---------------------------------------------------------------------- */

int FixStoreTets::unpack_exchange(int nlocal, double *buf)
{
  int m = 0;
  const int ne = (int) buf[m++];
  if (ne > maxper) set_capacity(ne);
  nelem[nlocal] = ne;
  const int n = ne * nother;
  for (int k = 0; k < n; k++) elem[nlocal][k] = (tagint) ubuf(buf[m++]).i;
  return m;
}

/* ---------------------------------------------------------------------- */

int FixStoreTets::pack_restart(int i, double *buf)
{
  int m = 0;
  // first value is the size of this fix's data, so other fixes can skip it
  buf[m++] = 2 + nelem[i] * nother;
  buf[m++] = nelem[i];
  const int n = nelem[i] * nother;
  for (int k = 0; k < n; k++) buf[m++] = ubuf(elem[i][k]).d;
  return m;
}

/* ---------------------------------------------------------------------- */

void FixStoreTets::unpack_restart(int nlocal, int nth)
{
  double **extra = atom->extra;

  // skip to the Nth set of extra values

  int m = 0;
  for (int i = 0; i < nth; i++) m += static_cast<int>(extra[nlocal][m]);
  m++;

  const int ne = static_cast<int>(extra[nlocal][m++]);
  if (ne > maxper) set_capacity(ne);
  nelem[nlocal] = ne;
  const int n = ne * nother;
  for (int k = 0; k < n; k++) elem[nlocal][k] = (tagint) ubuf(extra[nlocal][m++]).i;
}

/* ---------------------------------------------------------------------- */

int FixStoreTets::size_restart(int nlocal)
{ return 2 + nelem[nlocal] * nother; }

/* ---------------------------------------------------------------------- */

int FixStoreTets::maxsize_restart()
{ return 2 + maxper * nother; }

/* ---------------------------------------------------------------------- */

double FixStoreTets::memory_usage()
{
  double bytes = (double) nmax * sizeof(int);
  bytes += (double) nmax * maxper * nother * sizeof(tagint);
  bytes += (double) maxlocal * (nother + 1) * sizeof(double);
  return bytes;
}
