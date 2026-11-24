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
  void write_restart_settings(FILE *) override;
  void read_restart_settings(FILE *) override;
  int pack_forward_comm(int, int *, double *, int, int *) override;
  void unpack_forward_comm(int, int, double *) override;
  double single(int, double, int, int, double &) override;

 protected:
  void caclulate_interaction_force(const int i1, const int i2, double force[3]);

  void compute_PK1_stress(const double H[9], double P[9], double mu, double lambda);

  void compute_displacement_gradient(const int i, double dudX[9]);

  void invert_symmetric_3x3(const double X[6], double A[6]);

  double compute_tetrahedron_volume(const double *xI, const double *xJ1, const double *xJ2,
                                    const double *xJ3);

  void compute_cell_tensor(const double *xI, const double *xJ1, const double *xJ2,
                           const double *xJ3, double cellTensor[6]);

  void compute_zeta_increment(const double volume, const double A[6], const double XI[3],
                              const double XJ[3], double vec_out[3]);

  void update_zeta(const double tet_vol, const int i1, const double cellTensor[6],
                   const double XI[3], const double XJ[3], const int bond_ID);

  int find_bond_slot(const int i, const int j);

  enum { COMM_BOND, COMM_STRESS };

  double *k, *ecrit, *gamma;
  int smooth_flag, normalize_flag, volume_flag, index_vol, nmax, commflag;
  char *id_fix_property_atom;

  double **pkStress;

  void allocate();
  void store_data() override;
};

}    // namespace LAMMPS_NS

#endif
#endif
