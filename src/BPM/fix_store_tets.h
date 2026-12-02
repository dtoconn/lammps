/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifdef FIX_CLASS
// clang-format off
FixStyle(store/tets,FixStoreTets);
// clang-format on
#else

#ifndef LMP_FIX_STORE_TETS_H
#define LMP_FIX_STORE_TETS_H

#include "fix.h"

namespace LAMMPS_NS {

// Per-atom storage of the tetrahedra (3d) or triangles (2d) an atom belongs to.
// Every element is stored by each of its atoms, as the IDs of its other atoms in
// ascending order; the elements of an atom are kept sorted, so their order does
// not depend on the number of processors.  The data migrates with the atoms and
// is written to restart files.

class FixStoreTets : public Fix {
 public:
  FixStoreTets(class LAMMPS *, int, char **);
  ~FixStoreTets() override;
  int setmask() override;
  void init() override;
  void setup_post_neighbor() override;
  void post_neighbor() override;
  void min_post_neighbor() override;

  void grow_arrays(int) override;
  void copy_arrays(int, int, int) override;
  void set_arrays(int) override;
  int pack_exchange(int, double *) override;
  int unpack_exchange(int, double *) override;
  int pack_restart(int, double *) override;
  void unpack_restart(int, int) override;
  int size_restart(int) override;
  int maxsize_restart() override;
  double memory_usage() override;

  // interface for the commands and styles that create or use the elements

  int nothers() const { return nother; }    // other atoms per element: 3 (tets) or 2
  int num(int i) const { return nelem[i]; }
  const tagint *element(int i, int k) const { return &elem[i][k * nother]; }
  void add(int, const tagint *);    // add element to local atom i, others in any order
  void finalize();                  // sort elements, fit capacity to them (collective)
  bigint count();                   // global number of elements (collective)
  const char *element_name() const { return (nother == 3) ? "tetrahedra" : "triangles"; }

 protected:
  int nother;          // number of other atoms stored per element
  int maxper;          // capacity: max elements per atom (global after finalize())
  int nmax;            // size of the per-atom arrays
  int *nelem;          // number of elements of each atom
  tagint **elem;       // nmax x (maxper*nother) atom IDs
  int local_output;    // 1 if elements are offered as a local array
  int maxlocal;        // allocated rows of array_local

  void set_capacity(int);
  void update_local();
};

}    // namespace LAMMPS_NS

#endif
#endif
