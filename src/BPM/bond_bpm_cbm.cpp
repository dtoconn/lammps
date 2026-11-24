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

#include "bond_bpm_cbm.h"

#include "atom.h"
#include "bond.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "fix_bond_history.h"
#include "force.h"
#include "memory.h"
#include "modify.h"
#include "neighbor.h"
#include "update.h"

#include <cmath>
#include <cstdio>
#include <cstring>

static constexpr double EPSILON = 1e-10;

using namespace LAMMPS_NS;

/* ---------------------------------------------------------------------- */

BondBPMCBM::BondBPMCBM(LAMMPS *_lmp) :
    BondBPM(_lmp), k(nullptr), ecrit(nullptr), gamma(nullptr), id_fix_property_atom(nullptr)
{
  partial_flag = 1;
  smooth_flag = 1;
  normalize_flag = 0;
  writedata = 0;

  nhistory = 6;    // for 3D zeta vector (zeta_ij and zeta_ji)
  id_fix_bond_history = utils::strdup("HISTORY_BPM_CBM");

  single_extra = 1;
  svector = new double[1];

  comm_forward = atom->bond_per_atom + 1 + 9;

  commflag = COMM_BOND;
}

/* ---------------------------------------------------------------------- */

BondBPMCBM::~BondBPMCBM()
{
  delete[] svector;

  if (id_fix_property_atom) {
    modify->delete_fix(id_fix_property_atom);
    delete[] id_fix_property_atom;
  }

  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(k);
    memory->destroy(ecrit);
    memory->destroy(gamma);
    memory->destroy(pkStress);
  }
}

/* ----------------------------------------------------------------------
  Compute tetrahedron volume
------------------------------------------------------------------------- */

double BondBPMCBM::compute_tetrahedron_volume(const double *xI, const double *xJ1,
                                              const double *xJ2, const double *xJ3)
{
  // Compute edge vectors relative to vertex xI
  double x1 = xJ1[0] - xI[0], y1 = xJ1[1] - xI[1], z1 = xJ1[2] - xI[2];
  double x2 = xJ2[0] - xI[0], y2 = xJ2[1] - xI[1], z2 = xJ2[2] - xI[2];
  double x3 = xJ3[0] - xI[0], y3 = xJ3[1] - xI[1], z3 = xJ3[2] - xI[2];

  // Compute the scalar triple product (determinant)
  double det = x1 * (y2 * z3 - y3 * z2) - y1 * (x2 * z3 - x3 * z2) + z1 * (x2 * y3 - x3 * y2);

  // Volume is 1/6th of the absolute value of the determinant
  return std::abs(det) / 6.0;
}

// Equation (5) in S.O. Sperling et al. 2024
void BondBPMCBM::compute_cell_tensor(const double *xI, const double *xJ1, const double *xJ2,
                                     const double *xJ3, double cellTensor[6])
{
  const double *neighbors[3] = {xJ1, xJ2, xJ3};

  for (int k = 0; k < 3; ++k) {
    double dx = neighbors[k][0] - xI[0];
    double dy = neighbors[k][1] - xI[1];
    double dz = neighbors[k][2] - xI[2];

    cellTensor[0] += dx * dx;    // xx
    cellTensor[1] += dy * dy;    // yy
    cellTensor[2] += dz * dz;    // zz
    cellTensor[3] += dx * dy;    // xy
    cellTensor[4] += dx * dz;    // xz
    cellTensor[5] += dy * dz;    // yz
  }
}

void BondBPMCBM::compute_displacement_gradient(const int i, double dudX[9])
{
  double **x = atom->x;
  int *num_bond = atom->num_bond;
  tagint **bond_atom = atom->bond_atom;

  double vol_i = atom->dvector[index_vol][i];

  const double *xi = x[i];

  for (int p = 0; p < num_bond[i]; p++) {
    int j = atom->map(bond_atom[i][p]);

    const double *xj = x[j];

    const double dx = xj[0] - xi[0];
    const double dy = xj[1] - xi[1];
    const double dz = xj[2] - xi[2];

    double zeta_x = fix_bond_history->get_atom_value(i, p, 0);
    double zeta_y = fix_bond_history->get_atom_value(i, p, 1);
    double zeta_z = fix_bond_history->get_atom_value(i, p, 2);

    dudX[0] += 1. / vol_i * dx * zeta_x;    // xx
    dudX[1] += 1. / vol_i * dx * zeta_y;    // xy
    dudX[2] += 1. / vol_i * dx * zeta_z;    // xz

    dudX[3] += 1. / vol_i * dy * zeta_x;    // yx
    dudX[4] += 1. / vol_i * dy * zeta_y;    // yy
    dudX[5] += 1. / vol_i * dy * zeta_z;    // yz

    dudX[6] += 1. / vol_i * dz * zeta_x;    // zx
    dudX[7] += 1. / vol_i * dz * zeta_y;    // zy
    dudX[8] += 1. / vol_i * dz * zeta_z;    // zz
  }

  dudX[0] -= 1.0;
  dudX[4] -= 1.0;
  dudX[8] -= 1.0;
}

void BondBPMCBM::invert_symmetric_3x3(const double X[6], double A[6])
{
  // Determinant of symmetric 3x3
  double det = X[0] * (X[1] * X[2] - X[5] * X[5]) - X[3] * (X[3] * X[2] - X[5] * X[4]) +
      X[4] * (X[3] * X[5] - X[1] * X[4]);

  if (std::abs(det) < 1e-12) error->one(FLERR, "X tensor determinant less than 1e-14");

  double invdet = 1.0 / det;

  A[0] = (X[1] * X[2] - X[5] * X[5]) * invdet;    // xx
  A[1] = (X[0] * X[2] - X[4] * X[4]) * invdet;    // yy
  A[2] = (X[0] * X[1] - X[3] * X[3]) * invdet;    // zz
  A[3] = (X[4] * X[5] - X[3] * X[2]) * invdet;    // xy
  A[4] = (X[3] * X[5] - X[4] * X[1]) * invdet;    // xz
  A[5] = (X[3] * X[4] - X[0] * X[5]) * invdet;    // yz
}

// Equation (10) in S.O. Sperling et al. 2024
void BondBPMCBM::compute_zeta_increment(const double volume, const double X[6], const double XI[3],
                                        const double XJ[3], double vec_out[3])
{
  const double factor = volume / 4.0;

  const double dx = XJ[0] - XI[0];
  const double dy = XJ[1] - XI[1];
  const double dz = XJ[2] - XI[2];

  double A[6] = {0.0};
  invert_symmetric_3x3(X, A);

  // A layout: 0=xx, 1=yy, 2=zz, 3=xy, 4=xz, 5=yz
  vec_out[0] = factor * (A[0] * dx + A[3] * dy + A[4] * dz);
  vec_out[1] = factor * (A[3] * dx + A[1] * dy + A[5] * dz);
  vec_out[2] = factor * (A[4] * dx + A[5] * dy + A[2] * dz);
}

void BondBPMCBM::update_zeta(const double tetVol, const int i1, const double cellTensor[6],
                             const double XI[3], const double XJ[3], const int bondID)
{
  double zeta_inc[3] = {0.0};
  compute_zeta_increment(tetVol, cellTensor, XI, XJ, zeta_inc);

  double zeta_x_update = fix_bond_history->get_atom_value(i1, bondID, 0) + zeta_inc[0];
  double zeta_y_update = fix_bond_history->get_atom_value(i1, bondID, 1) + zeta_inc[1];
  double zeta_z_update = fix_bond_history->get_atom_value(i1, bondID, 2) + zeta_inc[2];

  fix_bond_history->update_atom_value(i1, bondID, 0, zeta_x_update);
  fix_bond_history->update_atom_value(i1, bondID, 1, zeta_y_update);
  fix_bond_history->update_atom_value(i1, bondID, 2, zeta_z_update);
}

int BondBPMCBM::find_bond_slot(const int i, const int j)
{
  const int nbonds = atom->num_bond[i];
  const tagint *bond_list = atom->bond_atom[i];
  const int tag_j = atom->tag[j];

  for (int m = 0; m < nbonds; ++m) {
    if (bond_list[m] == tag_j) return m;
  }

  error->one(FLERR, "Bond from atom i to j not found.");
}

// Neohookean elastic model
void BondBPMCBM::compute_PK1_stress(const double H[9], double P[9], double mu, double lambda)
{
  // 1. Construct Deformation Gradient F = I + H
  const double F[9] = {1.0 + H[0], H[1], H[2], H[3], 1.0 + H[4], H[5], H[6], H[7], 1.0 + H[8]};

  // 2. Compute Cofactor Matrix K = cof(F) = J * F^{-T}
  double K[9];
  K[0] = (F[4] * F[8] - F[5] * F[7]);     // K_xx
  K[1] = -(F[3] * F[8] - F[5] * F[6]);    // K_xy
  K[2] = (F[3] * F[7] - F[4] * F[6]);     // K_xz

  K[3] = -(F[1] * F[8] - F[2] * F[7]);    // K_yx
  K[4] = (F[0] * F[8] - F[2] * F[6]);     // K_yy
  K[5] = -(F[0] * F[7] - F[1] * F[6]);    // K_yz

  K[6] = (F[1] * F[5] - F[2] * F[4]);     // K_zx
  K[7] = -(F[0] * F[5] - F[2] * F[3]);    // K_zy
  K[8] = (F[0] * F[4] - F[1] * F[3]);     // K_zz

  // 3. Compute Determinant J = det(F) using row 0 contraction with cofactor matrix
  double J = F[0] * K[0] + F[1] * K[1] + F[2] * K[2];

  // Safeguard against non-physical cell inversion/excessive compression
  if (J <= 0.0) { error->one(FLERR, "Jacobian in constitutive model is less than zero"); }

  // 4. Compute scalar coefficient beta = (lambda * ln(J) - mu) / J
  const double logJ = std::log(J);
  const double beta = (lambda * logJ - mu) / J;

  // 5. Assemble PK1 stress tensor: P = mu * F + beta * K
  for (int k = 0; k < 9; ++k) { P[k] = mu * F[k] + beta * K[k]; }
}

// Equation (14) in S.O. Sperling et al. 2024
void BondBPMCBM::caclulate_interaction_force(const int i1, const int i2, double force[3])
{
  double P_i[9] = {0.};
  double P_j[9] = {0.};

  int b_ij = find_bond_slot(i1, i2);
  double zeta_ij[3] = {fix_bond_history->get_atom_value(i1, b_ij, 0),
                       fix_bond_history->get_atom_value(i1, b_ij, 1),
                       fix_bond_history->get_atom_value(i1, b_ij, 2)};

  int b_ji = find_bond_slot(i2, i1);
  double zeta_ji[3] = {fix_bond_history->get_atom_value(i2, b_ji, 0),
                       fix_bond_history->get_atom_value(i2, b_ji, 1),
                       fix_bond_history->get_atom_value(i2, b_ji, 2)};

  force[0] = P_j[0] * zeta_ji[0] + P_j[1] * zeta_ji[1] + P_j[2] * zeta_ji[2] - P_i[0] * zeta_ij[0] -
      P_i[1] * zeta_ij[1] - P_i[2] * zeta_ij[2];    // Row 0 (x)

  force[1] = P_j[3] * zeta_ji[0] + P_j[4] * zeta_ji[1] + P_j[5] * zeta_ji[2] - P_i[3] * zeta_ij[0] -
      P_i[4] * zeta_ij[1] - P_i[5] * zeta_ij[2];    // Row 1 (y)

  force[2] = P_j[6] * zeta_ji[0] + P_j[7] * zeta_ji[1] + P_j[8] * zeta_ji[2] - P_i[6] * zeta_ij[0] -
      P_i[7] * zeta_ij[1] - P_i[8] * zeta_ij[2];    // Row 2 (z)
}

/* ----------------------------------------------------------------------
  Store data for all bonds, called once
------------------------------------------------------------------------- */

void BondBPMCBM::store_data()
{
  int i1, i2, i3, i4, m, n, n2, n3, n4, type, shared;
  double **x = atom->x;

  int *num_bond = atom->num_bond;
  int **bond_type = atom->bond_type;
  tagint **bond_atom = atom->bond_atom;
  tagint *tag = atom->tag;
  int nlocal = atom->nlocal;
  int nghost = atom->nghost;

  // initialization of atom/nodal volumes
  double *vol = atom->dvector[index_vol];

  // send bond data to ghosts for identification of tets
  commflag = COMM_BOND;
  comm->forward_comm(this);

  // Identify tetrahedrons, order tag[i1] < tag[i2] < ...
  tagint tag1, tag2, tag3, tag4;
  int ntet = 0;
  for (i1 = 0; i1 < nlocal + nghost; i1++) {
    tag1 = tag[i1];

    // Find 2nd node
    for (n2 = 0; n2 < num_bond[i1]; n2++) {
      tag2 = bond_atom[i1][n2];
      i2 = atom->map(tag2);
      if (i2 == -1) error->one(FLERR, "Missing bond atom");
      if (tag2 <= tag1) continue;

      // Find 3rd node
      for (n3 = 0; n3 < num_bond[i1]; n3++) {
        tag3 = bond_atom[i1][n3];
        i3 = atom->map(tag3);
        if (i3 == -1) error->one(FLERR, "Missing bond atom");
        if (tag3 <= tag2) continue;

        // Check all mutually bonded
        shared = 0;
        for (n = 0; n < num_bond[i2]; n++) {
          if (bond_atom[i2][n] == tag3) {
            shared += 1;
            break;
          }
        }

        if (shared != 1) continue;

        // Find 4th node
        for (n4 = 0; n4 < num_bond[i1]; n4++) {
          tag4 = bond_atom[i1][n4];
          i4 = atom->map(tag4);
          if (i4 == -1) error->one(FLERR, "Missing bond atom");
          if (tag4 <= tag3) continue;

          // Check all mutually bonded
          shared = 0;
          for (n = 0; n < num_bond[i2]; n++) {
            if (bond_atom[i2][n] == tag4) {
              shared += 1;
              break;
            }
          }
          for (n = 0; n < num_bond[i3]; n++) {
            if (bond_atom[i3][n] == tag4) {
              shared += 1;
              break;
            }
          }
          if (shared != 2) continue;

          double tetVol = compute_tetrahedron_volume(x[i1], x[i2], x[i3], x[i4]);

          if (i1 < nlocal) {
            vol[i1] += tetVol / 4.;
            double cellTensorI1[6] = {0.0};
            compute_cell_tensor(x[i1], x[i2], x[i3], x[i4], cellTensorI1);
            update_zeta(tetVol, i1, cellTensorI1, x[i1], x[i2], find_bond_slot(i1, i2));
            update_zeta(tetVol, i1, cellTensorI1, x[i1], x[i3], find_bond_slot(i1, i3));
            update_zeta(tetVol, i1, cellTensorI1, x[i1], x[i4], find_bond_slot(i1, i4));
          }

          if (i2 < nlocal) {
            vol[i2] += tetVol / 4.;
            double cellTensorI2[6] = {0.0};
            compute_cell_tensor(x[i2], x[i3], x[i4], x[i1], cellTensorI2);
            update_zeta(tetVol, i2, cellTensorI2, x[i2], x[i1], find_bond_slot(i2, i1));
            update_zeta(tetVol, i2, cellTensorI2, x[i2], x[i3], find_bond_slot(i2, i3));
            update_zeta(tetVol, i2, cellTensorI2, x[i2], x[i4], find_bond_slot(i2, i4));
          }

          if (i3 < nlocal) {
            vol[i3] += tetVol / 4.;
            double cellTensorI3[6] = {0.0};
            compute_cell_tensor(x[i3], x[i4], x[i1], x[i2], cellTensorI3);
            update_zeta(tetVol, i3, cellTensorI3, x[i3], x[i1], find_bond_slot(i3, i1));
            update_zeta(tetVol, i3, cellTensorI3, x[i3], x[i2], find_bond_slot(i3, i2));
            update_zeta(tetVol, i3, cellTensorI3, x[i3], x[i4], find_bond_slot(i3, i4));
          }

          if (i4 < nlocal) {
            vol[i4] += tetVol / 4.;
            double cellTensorI4[6] = {0.0};
            compute_cell_tensor(x[i4], x[i1], x[i2], x[i3], cellTensorI4);
            update_zeta(tetVol, i4, cellTensorI4, x[i4], x[i1], find_bond_slot(i4, i1));
            update_zeta(tetVol, i4, cellTensorI4, x[i4], x[i2], find_bond_slot(i4, i2));
            update_zeta(tetVol, i4, cellTensorI4, x[i4], x[i3], find_bond_slot(i4, i3));
          }

          printf("Tet %d with volume %f between %d %d %d %d, n %d %d %d\n", ntet, tetVol, tag1,
                 tag2, tag3, tag4, n2, n3, n4);

          ntet += 1;
        }
      }
    }
  }
}

/* ---------------------------------------------------------------------- */

void BondBPMCBM::compute(int eflag, int vflag)
{
  pre_compute();

  int i1, i2, itmp, n, type, shared;
  tagint tag1, tag2, tag3, tag4;
  double delx, dely, delz, delvx, delvy, delvz;
  double e, rsq, r, r0, rinv, smooth, fbond, ebond, dot;

  ev_init(eflag, vflag);

  tagint *tag = atom->tag;
  double **x = atom->x;
  double **v = atom->v;
  double **f = atom->f;
  int **bondlist = neighbor->bondlist;
  int nbondlist = neighbor->nbondlist;
  int nlocal = atom->nlocal;
  int newton_bond = force->newton_bond;
  double dim = domain->dimension;
  double invdim = 1.0 / dim;

  double **bondstore = fix_bond_history->bondstore;
  const bool allow_breaks = (update->setupflag == 0) && break_flag;

  if (nmax < atom->nmax) {
    nmax = atom->nmax;
    memory->destroy(pkStress);
    memory->create(pkStress, nmax, 9, "cbm:first_pk_stress");
  }

  double dispGrad[9] = {0.0};
  for (i1 = 0; i1 < nlocal; ++i1) {
    *pkStress[i1] = {0.};
    printf("Particle %d\n", i1);
    compute_displacement_gradient(i1, dispGrad);

    printf(
        "Hxx: %f\n Hxy: %f\n Hxz: %f\n Hyx: %f\n Hyy: %f\n Hyz: %f\n Hzx: %f\n Hzy: %f\n Hzz: %f\n",
        dispGrad[0], dispGrad[1], dispGrad[2], dispGrad[3], dispGrad[4], dispGrad[5], dispGrad[6],
        dispGrad[7], dispGrad[8]);

    compute_PK1_stress(dispGrad, pkStress[i1], 1.0, 1.5);
  }

  commflag = COMM_STRESS;
  comm->forward_comm(this, 9);

  for (n = 0; n < nbondlist; n++) {
    printf("\nBond number %d: \n", n);
    i1 = bondlist[n][0];
    i2 = bondlist[n][1];

    auto bond = bondstore[n];

    double f_ip[3] = {0.0};
    caclulate_interaction_force(i1, i2, f_ip);

    if (newton_bond || i1 < nlocal) {
      f[i1][0] -= f_ip[0];
      f[i1][1] -= f_ip[1];
      f[i1][2] -= f_ip[2];
    }

    if (newton_bond || i2 < nlocal) {
      f[i2][0] += f_ip[0];
      f[i2][1] += f_ip[1];
      f[i2][2] += f_ip[2];
    }
  }

  // for (n = 0; n < nbondlist; n++) {

  //   // skip bond if already broken
  //   if (bondlist[n][2] <= 0) continue;

  //   i1 = bondlist[n][0];
  //   i2 = bondlist[n][1];
  //   type = bondlist[n][2];

  //   printf("Bond number: %d\n", n);

  //   double defGrad[9] = {0.0};
  //   compute_deformation_gradient(i1, defGrad);

  //   printf("Fxx: %f\n Fxy: %f\n Fxz: %f\n Fyx: %f\n Fyy: %f\n Fyz: %f\n Fzx: %f\n Fzy: %f\n Fzz: %f\n",
  //          defGrad[0], defGrad[1], defGrad[2], defGrad[3], defGrad[4], defGrad[5], defGrad[6], defGrad[7], defGrad[8]);

  //   // Ensure pair is always ordered to ensure numerical operations
  //   // are identical to minimize the possibility that a bond straddling
  //   // an mpi grid (newton off) doesn't break on one proc but not the other
  //   if (tag[i2] < tag[i1]) {
  //     itmp = i1;
  //     i1 = i2;
  //     i2 = itmp;
  //   }

  //   // Deformation gradient for atom i

  //   delx = x[i1][0] - x[i2][0];
  //   dely = x[i1][1] - x[i2][1];
  //   delz = x[i1][2] - x[i2][2];

  //   rsq = delx * delx + dely * dely + delz * delz;
  //   r = sqrt(rsq);

  //   // If bond hasn't been set (should be initialized to zero)
  //   r0 = bondstore[n][0];
  //   if (r0 < EPSILON || std::isnan(r0)) {
  //     r0 = bondstore[n][0] = r;
  //     process_new(n, i1, i2);
  //   }

  //   e = (r - r0) / r0;

  //   if ((fabs(e) > ecrit[type]) && allow_breaks) {
  //     bondlist[n][2] = 0;
  //     process_broken(i1, i2);
  //     continue;
  //   }

  //   rinv = 1.0 / r;
  //   if (normalize_flag)
  //     fbond = -k[type] * e;
  //   else
  //     fbond = -k[type] * (r - r0);

  //   if (eflag) ebond = -0.5 * fbond * (r - r0);

  //   delvx = v[i1][0] - v[i2][0];
  //   delvy = v[i1][1] - v[i2][1];
  //   delvz = v[i1][2] - v[i2][2];
  //   dot = delx * delvx + dely * delvy + delz * delvz;
  //   fbond -= gamma[type] * dot * rinv;
  //   fbond *= rinv;

  //   if (smooth_flag) {
  //     smooth = (r - r0) / (r0 * ecrit[type]);
  //     smooth *= smooth;
  //     smooth *= smooth;
  //     smooth *= smooth;
  //     smooth = 1 - smooth;
  //     fbond *= smooth;
  //   }

  //   if (newton_bond || i1 < nlocal) {
  //     f[i1][0] += delx * fbond;
  //     f[i1][1] += dely * fbond;
  //     f[i1][2] += delz * fbond;
  //   }

  //   if (newton_bond || i2 < nlocal) {
  //     f[i2][0] -= delx * fbond;
  //     f[i2][1] -= dely * fbond;
  //     f[i2][2] -= delz * fbond;
  //   }

  //   if (evflag) ev_tally(i1, i2, nlocal, newton_bond, ebond, fbond, delx, dely, delz);
  // }

  post_compute();
}

/* ---------------------------------------------------------------------- */

void BondBPMCBM::allocate()
{
  allocated = 1;
  const int np1 = atom->nbondtypes + 1;

  memory->create(k, np1, "bond:k");
  memory->create(ecrit, np1, "bond:ecrit");
  memory->create(gamma, np1, "bond:gamma");

  memory->create(setflag, np1, "bond:setflag");
  for (int i = 1; i < np1; i++) setflag[i] = 0;
  
  nmax = atom->nmax;
  memory->create(pkStress, nmax, 9, "cbm:first_pk_stress");
}

/* ----------------------------------------------------------------------
   set coeffs for one or more types
------------------------------------------------------------------------- */

void BondBPMCBM::coeff(int narg, char **arg)
{
  if ((!volume_flag && narg != 4) || (volume_flag && narg != 5))
    error->all(FLERR, "Incorrect args for bond coefficients" + utils::errorurl(21));
  if (!allocated) allocate();

  int ilo, ihi;
  utils::bounds(FLERR, arg[0], 1, atom->nbondtypes, ilo, ihi, error);

  double k_one = utils::numeric(FLERR, arg[1], false, lmp);
  double ecrit_one = utils::numeric(FLERR, arg[2], false, lmp);
  double gamma_one = utils::numeric(FLERR, arg[3], false, lmp);

  int count = 0;
  for (int i = ilo; i <= ihi; i++) {
    k[i] = k_one;
    ecrit[i] = ecrit_one;
    gamma[i] = gamma_one;
    setflag[i] = 1;
    count++;

    if (1.0 + ecrit[i] > max_stretch) max_stretch = 1.0 + ecrit[i];
  }

  if (count == 0) error->all(FLERR, "Incorrect args for bond coefficients" + utils::errorurl(21));
}

/* ----------------------------------------------------------------------
   check for correct settings and create fix
------------------------------------------------------------------------- */

void BondBPMCBM::init_style()
{
  BondBPM::init_style();

  if (comm->ghost_velocity == 0) error->all(FLERR, "Bond cbm requires ghost atoms store velocity");

  if (force->newton_bond == 1) error->all(FLERR, "Bond CBM requires newton off");

  if (domain->dimension == 2) error->all(FLERR, "Bond CBM currently only works in 3D");

  if (!id_fix_property_atom) {
    id_fix_property_atom = utils::strdup("BOND_BPM_CBM_FIX_PROPERTY_ATOM");
    modify->add_fix(
        fmt::format("{} all property/atom d_vol ghost yes writedata no", id_fix_property_atom));

    int tmp1 = 0, tmp2 = 0;
    index_vol = atom->find_custom("vol", tmp1, tmp2);
  }
}

/* ---------------------------------------------------------------------- */

void BondBPMCBM::settings(int narg, char **arg)
{
  BondBPM::settings(narg, arg);

  int iarg;
  for (std::size_t i = 0; i < leftover_iarg.size(); i++) {
    iarg = leftover_iarg[i];
    if (strcmp(arg[iarg], "smooth") == 0) {
      if (iarg + 1 > narg) error->all(FLERR, "Illegal bond bpm command, missing option for smooth");
      smooth_flag = utils::logical(FLERR, arg[iarg + 1], false, lmp);
      i += 1;
    } else if (strcmp(arg[iarg], "normalize") == 0) {
      if (iarg + 1 > narg)
        error->all(FLERR, "Illegal bond bpm command, missing option for normalize");
      normalize_flag = utils::logical(FLERR, arg[iarg + 1], false, lmp);
      i += 1;
    } else {
      error->all(FLERR, "Illegal bond bpm command, invalid argument {}", arg[iarg]);
    }
  }

  if (smooth_flag && !break_flag)
    error->all(FLERR, "Illegal bond bpm command, must turn off smoothing with break no option");
}

/* ----------------------------------------------------------------------
   proc 0 writes out coeffs to restart file
------------------------------------------------------------------------- */

void BondBPMCBM::write_restart(FILE *fp)
{
  BondBPM::write_restart(fp);
  write_restart_settings(fp);

  fwrite(&k[1], sizeof(double), atom->nbondtypes, fp);
  fwrite(&ecrit[1], sizeof(double), atom->nbondtypes, fp);
  fwrite(&gamma[1], sizeof(double), atom->nbondtypes, fp);
}

/* ----------------------------------------------------------------------
   proc 0 reads coeffs from restart file, bcasts them
------------------------------------------------------------------------- */

void BondBPMCBM::read_restart(FILE *fp)
{
  BondBPM::read_restart(fp);
  read_restart_settings(fp);
  allocate();

  if (comm->me == 0) {
    utils::sfread(FLERR, &k[1], sizeof(double), atom->nbondtypes, fp, nullptr, error);
    utils::sfread(FLERR, &ecrit[1], sizeof(double), atom->nbondtypes, fp, nullptr, error);
    utils::sfread(FLERR, &gamma[1], sizeof(double), atom->nbondtypes, fp, nullptr, error);
  }
  MPI_Bcast(&k[1], atom->nbondtypes, MPI_DOUBLE, 0, world);
  MPI_Bcast(&ecrit[1], atom->nbondtypes, MPI_DOUBLE, 0, world);
  MPI_Bcast(&gamma[1], atom->nbondtypes, MPI_DOUBLE, 0, world);

  for (int i = 1; i <= atom->nbondtypes; i++) setflag[i] = 1;
}

/* ----------------------------------------------------------------------
   proc 0 writes to restart file
 ------------------------------------------------------------------------- */

void BondBPMCBM::write_restart_settings(FILE *fp)
{
  fwrite(&smooth_flag, sizeof(int), 1, fp);
  fwrite(&normalize_flag, sizeof(int), 1, fp);
}

/* ----------------------------------------------------------------------
    proc 0 reads from restart file, bcasts
 ------------------------------------------------------------------------- */

void BondBPMCBM::read_restart_settings(FILE *fp)
{
  if (comm->me == 0) {
    utils::sfread(FLERR, &smooth_flag, sizeof(int), 1, fp, nullptr, error);
    utils::sfread(FLERR, &normalize_flag, sizeof(int), 1, fp, nullptr, error);
  }
  MPI_Bcast(&smooth_flag, 1, MPI_INT, 0, world);
  MPI_Bcast(&normalize_flag, 1, MPI_INT, 0, world);
}

/* ---------------------------------------------------------------------- */

double BondBPMCBM::single(int type, double rsq, int i, int j, double &fforce)
{
  if (type <= 0) return 0.0;

  double r0;
  for (int n = 0; n < atom->num_bond[i]; n++) {
    if (atom->bond_atom[i][n] == atom->tag[j]) r0 = fix_bond_history->get_atom_value(i, n, 0);
  }

  double r = sqrt(rsq);
  double rinv = 1.0 / r;
  double e = (r - r0) / r0;

  if (normalize_flag)
    fforce = -k[type] * e;
  else
    fforce = -k[type] * (r - r0);

  double ebond = -0.5 * fforce * (r - r0);

  double **x = atom->x;
  double **v = atom->v;
  double delx = x[i][0] - x[j][0];
  double dely = x[i][1] - x[j][1];
  double delz = x[i][2] - x[j][2];
  double delvx = v[i][0] - v[j][0];
  double delvy = v[i][1] - v[j][1];
  double delvz = v[i][2] - v[j][2];
  double dot = delx * delvx + dely * delvy + delz * delvz;
  fforce -= gamma[type] * dot * rinv;
  fforce *= rinv;

  if (smooth_flag) {
    double smooth = (r - r0) / (r0 * ecrit[type]);
    smooth *= smooth;
    smooth *= smooth;
    smooth *= smooth;
    smooth = 1 - smooth;
    fforce *= smooth;
  }

  // set single_extra quantities

  svector[0] = r0;

  return ebond;
}

/* ---------------------------------------------------------------------- */

int BondBPMCBM::pack_forward_comm(int n, int *list, double *buf, int /*pbc_flag*/, int * /*pbc*/)
{
  int m = 0;
  int *num_bond = atom->num_bond;
  tagint **bond_atom = atom->bond_atom;
  for (int ii = 0; ii < n; ii++) {
    int i = list[ii];
    if (commflag == COMM_BOND) {
      buf[m++] = ubuf(num_bond[i]).d;

      for (int nb = 0; nb < num_bond[i]; nb++) {
        buf[m++] = ubuf(bond_atom[i][nb]).d;
      }
    }

    if (commflag == COMM_STRESS) {
      for (int k = 0; k < 6; k++) {
        buf[m++] = pkStress[i][k];
      }
    }
  }
  return m;
}

/* ---------------------------------------------------------------------- */

void BondBPMCBM::unpack_forward_comm(int n, int first, double *buf)
{
  int m = 0;
  int *num_bond = atom->num_bond;
  tagint **bond_atom = atom->bond_atom;
  int last = first + n;
  for (int i = first; i < last; i++) {
    if (commflag == COMM_BOND) {
      num_bond[i] = ubuf(buf[m++]).i;
      for (int nb = 0; nb < num_bond[i]; nb++) {
        bond_atom[i][nb] = (tagint) ubuf(buf[m++]).i;
      }
    }

    if (commflag == COMM_STRESS) {
      for (int k = 0; k < 6; k++) {
        pkStress[i][k] = buf[m++];
      }
    }
  }
}
