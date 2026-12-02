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

#ifdef BOND_CLASS
// clang-format off
BondStyle(bpm/cbm,BondBPMCBM);
// clang-format on
#else

#ifndef LMP_BOND_BPM_CBM_H
#define LMP_BOND_BPM_CBM_H

#include "bond_bpm.h"

namespace LAMMPS_NS {

class BondBPMCBM : public BondBPM {
 public:
  BondBPMCBM(class LAMMPS *);
  ~BondBPMCBM() override;
  void compute(int, int) override;
  void coeff(int, char **) override;
  void init_style() override;
  void settings(int, char **) override;
  void write_restart(FILE *) override;
  void read_restart(FILE *) override;
  void write_data(FILE *) override;
  int pack_forward_comm(int, int *, double *, int, int *) override;
  void unpack_forward_comm(int, int, double *) override;
  double single(int, double, int, int, double &) override;
  double memory_usage() override;

 protected:
  // per-bond history layout, tag ordered (lo = lower atom ID of the bond)
  enum { R0 = 0, ZETA_LOHI = 1, ZETA_HILO = 4, NHISTORY = 7 };

  double *youngs, *poisson, *density;    // per bond type input (density 0 = not given)
  double mu, lambda;                     // Lame constants of the (single) material
  double rho;                            // its mass density, 0 if masses are not set
  int plane_stress, plane_set;           // 2d: plane stress (1) or plane strain (0)
  double damp_beta, damp_length;         // artificial viscosity parameter and length (0 = r0)
  double damp_coeff;                     // beta rho c0

  bigint stress_step;    // timestep of the last stress computation
  char *id_fix_vol;
  int index_vol, index_defgrad, index_stress;

  char *id_fix_tets;    // fix store/tets with the tetrahedra of each atom
  class FixStoreTets *fix_tets;

  int nmax;
  double **stress;    // per-atom first Piola-Kirchhoff stress P (F while it is summed up)
  double **cofac;     // per-atom cofactor J F^-T (with damping)

  void allocate();
  void store_data() override;
  void grow_peratom();
  void create_volume_property();
  int build_cloud(int, double &, int &, int &);
  void compute_stress(int, const double *, double *, double &, double *);
  double thickness_stretch(int, const double *);
};

}    // namespace LAMMPS_NS

#endif
#endif
