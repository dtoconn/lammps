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

/* ----------------------------------------------------------------------
   Continuum bond method (CBM):
     S.O. Sperling, J.P.M. Hoefnagels, K. van den Broek, M.G.D. Geers,
     J. Mech. Phys. Solids 182 (2024) 105469  (3d, Eqs. 5-14)
     Comput. Methods Appl. Mech. Engrg. 390 (2022) 114460  (2d)

   Each atom i owns a cloud of tetrahedra (triangles in 2d), taken from fix
   store/tets (filled e.g. by the bpm/delaunay command); the edges of every
   element must be bonds.  Its averaging volume is Omega_i = sum_tet V_tet/4
   (2d: area, sum_tri A_tri/3) and every bond i-j carries a bond vector
   zeta_ij = sum_{tet with i,j} V_tet/4 X^-1 . X_ij (2d: A_tri/3) in the
   reference configuration.  2d is plane strain (F_33 = 1) or plane stress
   (P_33 = 0), per unit thickness.  Per step:
     F_i  = 1/Omega_i sum_j x_ij (x) zeta_ij        (deformation gradient)
     P_i  = P(F_i)                                  (neo-Hookean stress)
     f_i  = sum_j (P_i . zeta_ij - P_j . zeta_ji)   (bond forces)
------------------------------------------------------------------------- */

#include "bond_bpm_cbm.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "fix_bond_history.h"
#include "fix_store_tets.h"
#include "force.h"
#include "math_extra.h"
#include "memory.h"
#include "modify.h"
#include "neighbor.h"
#include "update.h"

#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;

// a tet is skipped as degenerate (flat) if 6*|volume| < DEGEN_TOL*|A||B||C|
static constexpr double DEGEN_TOL = 1.0e-10;

// the per-bond helpers are file-local functions, so the compiler can inline them
// (with -fPIC, it does not inline functions that could be overridden at link time)

/* ----------------------------------------------------------------------
   force on atom 1 from its bond with atom 2, Eq. 14 of the 3d paper
     f = P_1 . zeta_12 - P_2 . zeta_21
   (the force on atom 2 is -f)
------------------------------------------------------------------------- */

static inline void bond_force(const double *P1, const double *P2, const double *z12,
                              const double *z21, double *fb)
{
  for (int a = 0; a < 3; a++)
    fb[a] = P1[3 * a] * z12[0] + P1[3 * a + 1] * z12[1] + P1[3 * a + 2] * z12[2] -
        P2[3 * a] * z21[0] - P2[3 * a + 1] * z21[1] - P2[3 * a + 2] * z21[2];
}

/* ----------------------------------------------------------------------
   artificial viscosity, Eqs. 21-23 of the 2d paper (Sperling et al. 2022),
   added to the force fb on atom 1 from its bond with atom 2:
     pi = -coeff l (v_12 . x_12) / (|x_12|^2 + 0.01 l^2),  coeff = beta rho c0
   is a viscous pressure (positive when the atoms approach), which acts like the
   stress -pi J F^-T of both atoms (K = J F^-T is the cofactor):
     fb -= pi (K_1 . zeta_12 - K_2 . zeta_21)
   with x_12 = x_2 - x_1, v_12 = v_2 - v_1, and the length l
------------------------------------------------------------------------- */

static inline void add_damping(double coeff, double l, const double *x1, const double *x2,
                               const double *v1, const double *v2, const double *K1,
                               const double *K2, const double *z12, const double *z21, double *fb)
{
  double dx[3], dv[3], fv[3];
  MathExtra::sub3(x2, x1, dx);
  MathExtra::sub3(v2, v1, dv);
  const double pi = -coeff * l * MathExtra::dot3(dv, dx) / (MathExtra::lensq3(dx) + 0.01 * l * l);
  bond_force(K1, K2, z12, z21, fv);
  fb[0] -= pi * fv[0];
  fb[1] -= pi * fv[1];
  fb[2] -= pi * fv[2];
}

/* ---------------------------------------------------------------------- */

BondBPMCBM::BondBPMCBM(LAMMPS *_lmp) :
    BondBPM(_lmp), youngs(nullptr), poisson(nullptr), density(nullptr), mu(0.0), lambda(0.0),
    rho(0.0), stress_step(-1), id_fix_vol(nullptr), index_vol(-1), index_defgrad(-1),
    index_stress(-1), id_fix_tets(nullptr), fix_tets(nullptr), nmax(0), stress(nullptr),
    cofac(nullptr)
{
  partial_flag = 1;
  writedata = 1;

  nhistory = NHISTORY;
  update_flag = 0;     // bond vectors are fixed after setup
  plane_stress = 0;    // 2d: plane strain by default
  plane_set = 0;
  damp_beta = 0.0;    // artificial viscosity (2d paper, Eqs. 21-23), off by default
  damp_length = 0.0;
  damp_coeff = 0.0;
  break_flag = 0;    // bond breaking is not implemented yet

  delete[] id_fix_bond_history;
  id_fix_bond_history = utils::strdup("HISTORY_BPM_CBM");

  single_extra = 4;
  svector = new double[4];

  // forward communication sends the 9 components of the stress
  comm_forward = 9;
}

/* ---------------------------------------------------------------------- */

BondBPMCBM::~BondBPMCBM()
{
  delete[] svector;

  if (id_fix_vol && modify->get_fix_by_id(id_fix_vol)) modify->delete_fix(id_fix_vol);
  delete[] id_fix_vol;
  delete[] id_fix_tets;

  memory->destroy(stress);
  memory->destroy(cofac);

  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(youngs);
    memory->destroy(poisson);
    memory->destroy(density);
  }
}

/* ----------------------------------------------------------------------
   neo-Hookean first Piola-Kirchhoff stress and strain energy density
     P   = mu F + (lambda ln J - mu) F^-T
     Psi = mu/2 (tr(F^T F) - 3) - mu ln J + lambda/2 (ln J)^2
   F and P are row-major 3x3; optionally returns the cofactor J F^-T
------------------------------------------------------------------------- */

void BondBPMCBM::compute_stress(int i, const double *F, double *P, double &psi, double *Kout)
{
  // cofactor matrix K = det(F) F^-T
  double K[9];
  K[0] = F[4] * F[8] - F[5] * F[7];
  K[1] = F[5] * F[6] - F[3] * F[8];
  K[2] = F[3] * F[7] - F[4] * F[6];
  K[3] = F[2] * F[7] - F[1] * F[8];
  K[4] = F[0] * F[8] - F[2] * F[6];
  K[5] = F[1] * F[6] - F[0] * F[7];
  K[6] = F[1] * F[5] - F[2] * F[4];
  K[7] = F[2] * F[3] - F[0] * F[5];
  K[8] = F[0] * F[4] - F[1] * F[3];

  const double J = F[0] * K[0] + F[1] * K[1] + F[2] * K[2];
  if (J <= 0.0)
    error->one(FLERR,
               "Bond style bpm/cbm: the material around atom {} is inverted (det F = {:.8g}); "
               "the timestep may be too large",
               atom->tag[i], J);

  const double lnJ = log(J);
  const double beta = (lambda * lnJ - mu) / J;
  double trC = 0.0;
  for (int k = 0; k < 9; k++) {
    P[k] = mu * F[k] + beta * K[k];
    trC += F[k] * F[k];
  }
  psi = 0.5 * mu * (trC - 3.0) - mu * lnJ + 0.5 * lambda * lnJ * lnJ;
  if (Kout)
    for (int k = 0; k < 9; k++) Kout[k] = K[k];
}

/* ----------------------------------------------------------------------
   2d plane stress: out-of-plane stretch t = F_33 with P_33 = 0 for the in-plane
   deformation gradient F (row-major 3x3, F_13 = F_23 = F_31 = F_32 = 0):
     P_33 = mu t + (lambda ln(J2 t) - mu)/t = 0,  J2 = F_11 F_22 - F_12 F_21
   i.e. g(t) = mu t^2 + lambda ln(J2 t) - mu = 0, solved by Newton iterations
------------------------------------------------------------------------- */

double BondBPMCBM::thickness_stretch(int i, const double *F)
{
  const double J2 = F[0] * F[4] - F[1] * F[3];
  if (J2 <= 0.0)
    error->one(FLERR,
               "Bond style bpm/cbm: the material around atom {} is inverted (det F = {:.8g}); "
               "the timestep may be too large",
               atom->tag[i], J2);

  double t = 1.0;
  for (int iter = 0; iter < 50; iter++) {
    const double g = mu * t * t + lambda * log(J2 * t) - mu;
    const double dg = 2.0 * mu * t + lambda / t;
    const double dt = g / dg;
    t -= dt;
    if (t <= 0.0) break;
    if (fabs(dt) <= 1.0e-15 * t) return t;
  }
  error->one(FLERR, "Bond style bpm/cbm: no plane stress state found for atom {}", atom->tag[i]);
  return 1.0;
}

/* ----------------------------------------------------------------------
   build the cloud of local atom i from its tets (triangles in 2d) in fix
   store/tets and the current (= reference) positions: averaging volume (area)
   omega and, for every intact bond i-j, both bond vectors zeta_ij and zeta_ji,
   written to i's bond history slots.  Every element containing edge i-j also
   contains i, so i's elements are enough for both directions.
   3d, tet {i,a,b,c} with A,B,C = X_ia,X_ib,X_ic and s = sign(A.(BxC)),
   Eq. 10 of the 3d paper is equivalent to
     psi_ia = s (BxC)/24, psi_ib = s (CxA)/24, psi_ic = s (AxB)/24
     psi_ai = psi_bi = psi_ci = -(psi_ia + psi_ib + psi_ic),  Omega_i += V/4
   2d, triangle {i,a,b} with A,B = X_ia,X_ib and s = sign((AxB).z), Eq. 7 of
   the 2d paper is equivalent to
     psi_ia = s (B_y, -B_x)/6, psi_ib = s (-A_y, A_x)/6
     psi_ai = psi_bi = -(psi_ia + psi_ib),  Omega_i += area/3
   returns the number of elements; counts degenerate ones and bonds in none
------------------------------------------------------------------------- */

int BondBPMCBM::build_cloud(int i, double &omega, int &ndegen, int &norphan)
{
  double **x = atom->x;
  tagint *tag = atom->tag;
  tagint *partner = atom->bond_atom[i];
  int *type = atom->bond_type[i];
  const int nb = atom->num_bond[i];

  // per bond slot of i: sums of zeta_ij and zeta_ji, number of elements with edge i-j
  struct Slot {
    double zout[3] = {0.0, 0.0, 0.0};
    double zin[3] = {0.0, 0.0, 0.0};
    int nelem = 0;
  };
  std::vector<Slot> slots(nb);

  const int nother = fix_tets->nothers();
  const char *name = (nother == 3) ? "tetrahedron" : "triangle";
  int ntet = 0;
  omega = 0.0;
  double A[3], B[3], C[3], bxc[3], cxa[3], axb[3];
  double *edge[3] = {A, B, C};
  int slot[3];
  for (int k = 0; k < fix_tets->num(i); k++) {
    const tagint *others = fix_tets->element(i, k);

    // bond slots of i for the other atoms, and the edge vectors from i

    for (int v = 0; v < nother; v++) {
      slot[v] = -1;
      for (int m = 0; m < nb; m++)
        if ((partner[m] == others[v]) && (type[m] > 0)) slot[v] = m;
      if (slot[v] < 0)
        error->one(FLERR, "Bond style bpm/cbm: atoms {} and {} share a {} but are not bonded",
                   tag[i], others[v], name);
      int j = atom->map(others[v]);
      if (j < 0)
        error->one(FLERR, "Bond style bpm/cbm: atom {} of a {} of atom {} is missing", others[v],
                   name, tag[i]);
      j = domain->closest_image(i, j);
      MathExtra::sub3(x[j], x[i], edge[v]);
    }

    if (nother == 2) {
      const double c = A[0] * B[1] - A[1] * B[0];    // 2 x signed area
      const double scale = sqrt(A[0] * A[0] + A[1] * A[1]) * sqrt(B[0] * B[0] + B[1] * B[1]);
      if (fabs(c) < DEGEN_TOL * scale) {
        ndegen++;
        continue;
      }
      const double s = ((c > 0.0) ? 1.0 : -1.0) / 6.0;
      const double pa[2] = {s * B[1], -s * B[0]};
      const double pb[2] = {-s * A[1], s * A[0]};
      Slot &sa = slots[slot[0]];
      Slot &sb = slots[slot[1]];
      for (int d = 0; d < 2; d++) {
        const double pin = -(pa[d] + pb[d]);
        sa.zout[d] += pa[d];
        sb.zout[d] += pb[d];
        sa.zin[d] += pin;
        sb.zin[d] += pin;
      }
      sa.nelem++;
      sb.nelem++;
      omega += fabs(c) / 6.0;
      ntet++;
      continue;
    }

    MathExtra::cross3(B, C, bxc);
    MathExtra::cross3(C, A, cxa);
    MathExtra::cross3(A, B, axb);
    const double trip = MathExtra::dot3(A, bxc);    // 6 x signed volume
    const double scale = MathExtra::len3(A) * MathExtra::len3(B) * MathExtra::len3(C);
    if (fabs(trip) < DEGEN_TOL * scale) {
      ndegen++;
      continue;
    }
    const double s = ((trip > 0.0) ? 1.0 : -1.0) / 24.0;
    Slot &sa = slots[slot[0]];
    Slot &sb = slots[slot[1]];
    Slot &sc = slots[slot[2]];
    for (int d = 0; d < 3; d++) {
      const double pa = s * bxc[d];
      const double pb = s * cxa[d];
      const double pc = s * axb[d];
      const double pin = -(pa + pb + pc);
      sa.zout[d] += pa;
      sb.zout[d] += pb;
      sc.zout[d] += pc;
      sa.zin[d] += pin;
      sb.zin[d] += pin;
      sc.zin[d] += pin;
    }
    sa.nelem++;
    sb.nelem++;
    sc.nelem++;
    omega += fabs(trip) / 24.0;
    ntet++;
  }

  // store the records of all intact bonds, oriented from the lower to the higher atom ID

  double del[3];
  for (int m = 0; m < nb; m++) {
    if (type[m] <= 0) continue;
    int j = atom->map(partner[m]);
    if (j < 0)
      error->one(FLERR, "Bond style bpm/cbm: bond partner {} of atom {} is missing", partner[m],
                 tag[i]);
    j = domain->closest_image(i, j);
    MathExtra::sub3(x[j], x[i], del);
    if (slots[m].nelem == 0) norphan++;
    const int lo = (tag[i] < partner[m]);
    const double *zlohi = lo ? slots[m].zout : slots[m].zin;
    const double *zhilo = lo ? slots[m].zin : slots[m].zout;
    fix_bond_history->update_atom_value(i, m, R0, MathExtra::len3(del));
    for (int d = 0; d < 3; d++) {
      fix_bond_history->update_atom_value(i, m, ZETA_LOHI + d, zlohi[d]);
      fix_bond_history->update_atom_value(i, m, ZETA_HILO + d, zhilo[d]);
    }
  }

  return ntet;
}

/* ----------------------------------------------------------------------
   set up the tet clouds of all local atoms, called once before the first
   force computation (BondBPM::pre_compute() then rebuilds bondstore)
------------------------------------------------------------------------- */

void BondBPMCBM::store_data()
{
  double *vol = atom->dvector[index_vol];
  bigint ntet_local = 0;
  int ndegen = 0, norphan = 0, nisolated = 0;
  double vol_local = 0.0;
  for (int i = 0; i < atom->nlocal; i++) {
    const int nt = build_cloud(i, vol[i], ndegen, norphan);
    ntet_local += nt;
    vol_local += vol[i];
    if (nt == 0) nisolated++;
  }

  // each tet is stored by each of its 4 atoms and every atom is owned by
  // exactly one processor, so the global count must be a multiple of 4

  bigint ntet_all;
  double vol_all;
  int counts[3] = {ndegen, norphan, nisolated}, counts_all[3];
  MPI_Allreduce(&ntet_local, &ntet_all, 1, MPI_LMP_BIGINT, MPI_SUM, world);
  MPI_Allreduce(&vol_local, &vol_all, 1, MPI_DOUBLE, MPI_SUM, world);
  MPI_Allreduce(counts, counts_all, 3, MPI_INT, MPI_SUM, world);

  const int nvert = fix_tets->nothers() + 1;
  const char *names = fix_tets->element_name();
  if (ntet_all % nvert)
    error->all(FLERR,
               "Bond style bpm/cbm: the {} in fix {} are not stored by all of their atoms ({} "
               "atom-element pairs is not a multiple of {})",
               names, id_fix_tets, ntet_all, nvert);

  // per-atom mass from the density in the reference configuration, m_i = rho Omega_i;
  // atoms in no tetrahedron keep their mass, which must then have been set before

  double mass_all = 0.0;
  if (rho > 0.0) {
    double *rmass = atom->rmass;
    double mass_local = 0.0;
    int nmassless = 0, nmassless_all;
    for (int i = 0; i < atom->nlocal; i++) {
      if (vol[i] > 0.0)
        rmass[i] = rho * vol[i];
      else if (rmass[i] <= 0.0)
        nmassless++;
      mass_local += rmass[i];
    }
    MPI_Allreduce(&nmassless, &nmassless_all, 1, MPI_INT, MPI_SUM, world);
    MPI_Allreduce(&mass_local, &mass_all, 1, MPI_DOUBLE, MPI_SUM, world);
    if (nmassless_all)
      error->all(FLERR,
                 "Bond style bpm/cbm: {} atoms belong to no element of fix {} and have no mass; "
                 "set their mass with the set command or remove them",
                 nmassless_all, id_fix_tets);
  }

  if (comm->me == 0) {
    utils::logmesg(lmp, "Bond style bpm/cbm: {} {}, total {} {:.10g}\n", ntet_all / nvert, names,
                   (nvert == 3) ? "area" : "volume", vol_all);
    if (nvert == 3)
      utils::logmesg(lmp, "  2d: plane {}, per unit thickness\n",
                     plane_stress ? "stress" : "strain");
    if (rho > 0.0)
      utils::logmesg(lmp, "  per-atom masses from density {}: total mass {:.10g}\n", rho, mass_all);
    if (damp_beta > 0.0)
      utils::logmesg(lmp, "  artificial viscosity beta {}, rho c0 = {:.8g}, length {}\n", damp_beta,
                     damp_coeff / damp_beta,
                     (damp_length > 0.0) ? fmt::format("{}", damp_length) : "bond length r0");
    if (counts_all[0])
      error->warning(FLERR, "Bond style bpm/cbm: skipped {} flat (degenerate) {}",
                     counts_all[0] / nvert, names);
    if (counts_all[1])
      error->warning(FLERR,
                     "Bond style bpm/cbm: {} bonds belong to no element of fix {} and carry no "
                     "force",
                     counts_all[1] / 2, id_fix_tets);
    if (counts_all[2])
      error->warning(FLERR,
                     "Bond style bpm/cbm: {} atoms belong to no element of fix {} and carry no "
                     "stress",
                     counts_all[2], id_fix_tets);
  }
}

/* ---------------------------------------------------------------------- */

void BondBPMCBM::grow_peratom()
{
  if ((atom->nmax <= nmax) && ((damp_beta == 0.0) || cofac)) return;
  nmax = MAX(nmax, atom->nmax);
  memory->destroy(stress);
  memory->destroy(cofac);
  memory->create(stress, nmax, 9, "bond/cbm:stress");
  if (damp_beta > 0.0) memory->create(cofac, nmax, 9, "bond/cbm:cofac");
}

/* ---------------------------------------------------------------------- */

void BondBPMCBM::compute(int eflag, int vflag)
{
  pre_compute();
  ev_init(eflag, vflag);
  grow_peratom();

  double **x = atom->x;
  double **v = atom->v;
  double **f = atom->f;
  tagint *tag = atom->tag;
  const double *vol = atom->dvector[index_vol];
  int **bondlist = neighbor->bondlist;
  const int nbondlist = neighbor->nbondlist;
  const int nlocal = atom->nlocal;
  const int newton_bond = force->newton_bond;
  const int dim2 = (domain->dimension == 2);
  const int damp = (damp_beta > 0.0);
  double **bondstore = fix_bond_history->bondstore;

  // 1. deformation gradient of local atoms, Eq. 11, summed up in stress[]:
  //      F_i Omega_i = sum_j x_ij (x) zeta_ij,  x_ij = x_j - x_i
  //    with newton bond off, every bond of a local atom is in the list exactly once;
  //    z12 = zeta_12 and z21 = zeta_21 for the listed order of the two atoms

  for (int i = 0; i < nlocal; i++)
    for (int k = 0; k < 9; k++) stress[i][k] = 0.0;

  for (int n = 0; n < nbondlist; n++) {
    if (bondlist[n][2] <= 0) continue;
    const int i1 = bondlist[n][0];
    const int i2 = bondlist[n][1];
    const int lo = (tag[i1] < tag[i2]);
    const double *zp12 = &bondstore[n][lo ? ZETA_LOHI : ZETA_HILO];
    const double *zp21 = &bondstore[n][lo ? ZETA_HILO : ZETA_LOHI];
    const double z12[3] = {zp12[0], zp12[1], zp12[2]};
    const double z21[3] = {zp21[0], zp21[1], zp21[2]};
    const double del[3] = {x[i2][0] - x[i1][0], x[i2][1] - x[i1][1], x[i2][2] - x[i1][2]};
    if (i1 < nlocal) {
      double *sum = stress[i1];
      for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) sum[3 * a + b] += del[a] * z12[b];
    }
    if (i2 < nlocal) {
      double *sum = stress[i2];
      for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) sum[3 * a + b] -= del[a] * z21[b];
    }
  }

  // 2. stress and energy of local atoms, replacing the sums of step 1

  double **outF = (index_defgrad >= 0) ? atom->darray[index_defgrad] : nullptr;
  double **outP = (index_stress >= 0) ? atom->darray[index_stress] : nullptr;
  double F[9], psi;
  for (int i = 0; i < nlocal; i++) {
    double *P = stress[i];
    if (vol[i] > 0.0) {
      const double volinv = 1.0 / vol[i];
      for (int k = 0; k < 9; k++) F[k] = P[k] * volinv;
      if (dim2) {
        // in-plane deformation only; out-of-plane stretch from plane strain or stress
        F[2] = F[5] = F[6] = F[7] = 0.0;
        F[8] = plane_stress ? thickness_stretch(i, F) : 1.0;
      }
      compute_stress(i, F, P, psi, damp ? cofac[i] : nullptr);
    } else {
      // atom in no element: no deformation measure, no stress
      for (int k = 0; k < 9; k++) {
        F[k] = (k % 4 == 0) ? 1.0 : 0.0;
        P[k] = 0.0;
        if (damp) cofac[i][k] = 0.0;
      }
      psi = 0.0;
    }
    if (outF)
      for (int k = 0; k < 9; k++) outF[i][k] = F[k];
    if (outP)
      for (int k = 0; k < 9; k++) outP[i][k] = P[k];
    if (eflag_global) energy += vol[i] * psi;
    if (eflag_atom) eatom[i] += vol[i] * psi;
  }

  // 3. stress of ghost atoms

  comm->forward_comm(this);
  stress_step = update->ntimestep;

  // 4. bond forces, Eq. 14 (3d paper) / Eq. 18 (2d paper)
  //    Bonds are evaluated with i1 = lower atom ID (as in bpm/rotational), so that both
  //    processors sharing a bond evaluate it with the same operands in the same order.

  double fb[3], del[3];
  for (int n = 0; n < nbondlist; n++) {
    if (bondlist[n][2] <= 0) continue;
    const int swap = (tag[bondlist[n][1]] < tag[bondlist[n][0]]);
    const int i1 = bondlist[n][swap];
    const int i2 = bondlist[n][1 - swap];
    const double *bs = bondstore[n];
    const double z12[3] = {bs[ZETA_LOHI], bs[ZETA_LOHI + 1], bs[ZETA_LOHI + 2]};
    const double z21[3] = {bs[ZETA_HILO], bs[ZETA_HILO + 1], bs[ZETA_HILO + 2]};
    bond_force(stress[i1], stress[i2], z12, z21, fb);
    if (damp)
      add_damping(damp_coeff, (damp_length > 0.0) ? damp_length : bs[R0], x[i1], x[i2], v[i1],
                  v[i2], cofac[i1], cofac[i2], z12, z21, fb);

    if (i1 < nlocal) {
      f[i1][0] += fb[0];
      f[i1][1] += fb[1];
      f[i1][2] += fb[2];
    }
    if (i2 < nlocal) {
      f[i2][0] -= fb[0];
      f[i2][1] -= fb[1];
      f[i2][2] -= fb[2];
    }

    if (evflag) {
      MathExtra::sub3(x[i1], x[i2], del);
      ev_tally_xyz(i1, i2, nlocal, newton_bond, 0.0, fb[0], fb[1], fb[2], del[0], del[1], del[2]);
    }
  }

  post_compute();
}

/* ---------------------------------------------------------------------- */

void BondBPMCBM::allocate()
{
  allocated = 1;
  const int np1 = atom->nbondtypes + 1;

  memory->create(youngs, np1, "bond:youngs");
  memory->create(poisson, np1, "bond:poisson");
  memory->create(density, np1, "bond:density");
  memory->create(setflag, np1, "bond:setflag");
  for (int i = 0; i < np1; i++) {
    setflag[i] = 0;
    density[i] = 0.0;
  }
}

/* ----------------------------------------------------------------------
   set coeffs for one or more types: E nu [rho]
   with the mass density rho, the per-atom masses are set to rho * volume
------------------------------------------------------------------------- */

void BondBPMCBM::coeff(int narg, char **arg)
{
  if ((narg != 3) && (narg != 4))
    error->all(FLERR, "Incorrect args for bond coefficients" + utils::errorurl(21));
  if (!allocated) allocate();

  int ilo, ihi;
  utils::bounds(FLERR, arg[0], 1, atom->nbondtypes, ilo, ihi, error);

  const double youngs_one = utils::numeric(FLERR, arg[1], false, lmp);
  const double poisson_one = utils::numeric(FLERR, arg[2], false, lmp);
  if (youngs_one <= 0.0)
    error->all(FLERR, 1, "Bond style bpm/cbm requires a Young's modulus E > 0");
  if ((poisson_one <= -1.0) || (poisson_one >= 0.5))
    error->all(FLERR, 2, "Bond style bpm/cbm requires a Poisson ratio -1 < nu < 0.5");
  double density_one = 0.0;
  if (narg == 4) {
    density_one = utils::numeric(FLERR, arg[3], false, lmp);
    if (density_one <= 0.0) error->all(FLERR, 3, "Bond style bpm/cbm requires a density > 0");
  }

  int count = 0;
  for (int i = ilo; i <= ihi; i++) {
    youngs[i] = youngs_one;
    poisson[i] = poisson_one;
    density[i] = density_one;
    setflag[i] = 1;
    count++;
  }

  if (count == 0) error->all(FLERR, "Incorrect args for bond coefficients" + utils::errorurl(21));
}

/* ----------------------------------------------------------------------
   check for correct settings and create fixes
------------------------------------------------------------------------- */

void BondBPMCBM::init_style()
{
  BondBPM::init_style();

  if (force->newton_bond) error->all(FLERR, "Bond style bpm/cbm requires newton bond off");
  if ((domain->dimension == 3) && plane_set)
    error->all(FLERR, "Bond style bpm/cbm keyword plane is only used for 2d simulations");
  if (hybrid_flag) error->all(FLERR, "Bond style bpm/cbm cannot be used with bond style hybrid");

  // the stress of an atom combines all of its bonds, so all bond types must
  // describe the same material

  for (int i = 2; i <= atom->nbondtypes; i++)
    if ((youngs[i] != youngs[1]) || (poisson[i] != poisson[1]) || (density[i] != density[1]))
      error->all(FLERR,
                 "Bond style bpm/cbm currently requires the same E, nu, and density for all bond "
                 "types");
  mu = youngs[1] / (2.0 * (1.0 + poisson[1]));
  lambda = youngs[1] * poisson[1] / ((1.0 + poisson[1]) * (1.0 - 2.0 * poisson[1]));
  rho = density[1];
  if ((rho > 0.0) && !atom->rmass_flag)
    error->all(FLERR,
               "Bond style bpm/cbm with a density requires per-atom masses, e.g. from "
               "fix property/atom rmass");

  // per-atom averaging volume (created in settings(), but not when the bond
  // style was read from a restart file)

  create_volume_property();

  int flag, cols;
  index_vol = atom->find_custom("cbm_vol", flag, cols);
  if ((index_vol < 0) || (flag != 1) || (cols != 0))
    error->all(FLERR, "Bond style bpm/cbm could not find its per-atom volume d_cbm_vol");

  // optional per-atom output of F and P, declared by the user with
  //   fix ID all property/atom d2_cbm_F 9 d2_cbm_P 9

  index_defgrad = atom->find_custom("cbm_F", flag, cols);
  if ((index_defgrad >= 0) && ((flag != 1) || (cols != 9)))
    error->all(FLERR, "Bond style bpm/cbm: per-atom property cbm_F must be declared as d2_cbm_F 9");
  index_stress = atom->find_custom("cbm_P", flag, cols);
  if ((index_stress >= 0) && ((flag != 1) || (cols != 9)))
    error->all(FLERR, "Bond style bpm/cbm: per-atom property cbm_P must be declared as d2_cbm_P 9");

  // artificial viscosity: pi = -beta l rho c0 ..., with the P-wave speed c0 = sqrt(M/rho)
  // (M = lambda + 2 mu in 3d and plane strain, E/(1-nu^2) in plane stress)

  if (damp_beta > 0.0) {
    if (rho <= 0.0)
      error->all(FLERR, "Bond style bpm/cbm damping requires a density in bond_coeff");
    if (!comm->ghost_velocity)
      error->all(FLERR,
                 "Bond style bpm/cbm damping requires ghost velocities, use comm_modify vel yes");
    const double modulus = ((domain->dimension == 2) && plane_stress)
        ? youngs[1] / (1.0 - poisson[1] * poisson[1])
        : lambda + 2.0 * mu;
    damp_coeff = damp_beta * rho * sqrt(modulus / rho);
  }
  comm_forward = (damp_beta > 0.0) ? 18 : 9;

  // tetrahedra of each atom (the tets keyword is required by settings())

  fix_tets = dynamic_cast<FixStoreTets *>(modify->get_fix_by_id(id_fix_tets));
  if (!fix_tets)
    error->all(FLERR, "Bond style bpm/cbm could not find fix store/tets with ID {}", id_fix_tets);
  if (fix_tets->nothers() != domain->dimension)
    error->all(FLERR, "Bond style bpm/cbm requires fix {} to store {} in a {}d simulation",
               id_fix_tets, (domain->dimension == 3) ? "tetrahedra" : "triangles",
               domain->dimension);
}

/* ---------------------------------------------------------------------- */

void BondBPMCBM::settings(int narg, char **arg)
{
  BondBPM::settings(narg, arg);

  for (std::size_t i = 0; i < leftover_iarg.size(); i++) {
    const int iarg = leftover_iarg[i];
    if (strcmp(arg[iarg], "tets") == 0) {
      if (iarg + 1 >= narg) utils::missing_cmd_args(FLERR, "bond_style bpm/cbm tets", error);
      delete[] id_fix_tets;
      id_fix_tets = utils::strdup(arg[iarg + 1]);
      i++;    // the fix ID is the next unprocessed argument
    } else if (strcmp(arg[iarg], "damping") == 0) {
      if (iarg + 1 >= narg) utils::missing_cmd_args(FLERR, "bond_style bpm/cbm damping", error);
      damp_beta = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
      if (damp_beta < 0.0) error->all(FLERR, iarg + 1, "Bond style bpm/cbm damping must be >= 0");
      i++;
    } else if (strcmp(arg[iarg], "damping/length") == 0) {
      if (iarg + 1 >= narg)
        utils::missing_cmd_args(FLERR, "bond_style bpm/cbm damping/length", error);
      damp_length = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
      if (damp_length <= 0.0)
        error->all(FLERR, iarg + 1, "Bond style bpm/cbm damping/length must be > 0");
      i++;
    } else if (strcmp(arg[iarg], "plane") == 0) {
      if (iarg + 1 >= narg) utils::missing_cmd_args(FLERR, "bond_style bpm/cbm plane", error);
      if (strcmp(arg[iarg + 1], "strain") == 0)
        plane_stress = 0;
      else if (strcmp(arg[iarg + 1], "stress") == 0)
        plane_stress = 1;
      else
        error->all(FLERR, iarg + 1, "Bond style bpm/cbm plane must be strain or stress, not {}",
                   arg[iarg + 1]);
      plane_set = 1;
      i++;
    } else {
      error->all(FLERR, iarg, "Unknown bond style bpm/cbm keyword {}", arg[iarg]);
    }
  }
  if (!id_fix_tets) error->all(FLERR, "Bond style bpm/cbm requires the tets keyword");

  if (break_flag)
    error->all(FLERR, "Bond style bpm/cbm does not support bond breaking yet, use 'break no'");

  // create the per-atom volume now, so computes and dumps can refer to it before a run
  create_volume_property();
}

/* ----------------------------------------------------------------------
   per-atom averaging volume d_cbm_vol, migrates with atoms and is stored in
   restart files
------------------------------------------------------------------------- */

void BondBPMCBM::create_volume_property()
{
  if (id_fix_vol) return;
  id_fix_vol = utils::strdup("BOND_BPM_CBM_VOLUME");
  modify->add_fix(fmt::format("{} all property/atom d_cbm_vol writedata no", id_fix_vol));
}

/* ----------------------------------------------------------------------
   proc 0 writes out coeffs to restart file
------------------------------------------------------------------------- */

void BondBPMCBM::write_restart(FILE *fp)
{
  BondBPM::write_restart(fp);

  const int n = strlen(id_fix_tets) + 1;
  fwrite(&n, sizeof(int), 1, fp);
  fwrite(id_fix_tets, sizeof(char), n, fp);
  fwrite(&plane_stress, sizeof(int), 1, fp);
  fwrite(&damp_beta, sizeof(double), 1, fp);
  fwrite(&damp_length, sizeof(double), 1, fp);
  fwrite(&youngs[1], sizeof(double), atom->nbondtypes, fp);
  fwrite(&poisson[1], sizeof(double), atom->nbondtypes, fp);
  fwrite(&density[1], sizeof(double), atom->nbondtypes, fp);
}

/* ----------------------------------------------------------------------
   proc 0 reads coeffs from restart file, bcasts them
------------------------------------------------------------------------- */

void BondBPMCBM::read_restart(FILE *fp)
{
  BondBPM::read_restart(fp);
  allocate();

  int n = 0;
  if (comm->me == 0) utils::sfread(FLERR, &n, sizeof(int), 1, fp, nullptr, error);
  MPI_Bcast(&n, 1, MPI_INT, 0, world);
  delete[] id_fix_tets;
  id_fix_tets = new char[n];
  if (comm->me == 0) utils::sfread(FLERR, id_fix_tets, sizeof(char), n, fp, nullptr, error);
  MPI_Bcast(id_fix_tets, n, MPI_CHAR, 0, world);
  if (comm->me == 0) {
    utils::sfread(FLERR, &plane_stress, sizeof(int), 1, fp, nullptr, error);
    utils::sfread(FLERR, &damp_beta, sizeof(double), 1, fp, nullptr, error);
    utils::sfread(FLERR, &damp_length, sizeof(double), 1, fp, nullptr, error);
  }
  MPI_Bcast(&plane_stress, 1, MPI_INT, 0, world);
  MPI_Bcast(&damp_beta, 1, MPI_DOUBLE, 0, world);
  MPI_Bcast(&damp_length, 1, MPI_DOUBLE, 0, world);

  if (comm->me == 0) {
    utils::sfread(FLERR, &youngs[1], sizeof(double), atom->nbondtypes, fp, nullptr, error);
    utils::sfread(FLERR, &poisson[1], sizeof(double), atom->nbondtypes, fp, nullptr, error);
    utils::sfread(FLERR, &density[1], sizeof(double), atom->nbondtypes, fp, nullptr, error);
  }
  MPI_Bcast(&youngs[1], atom->nbondtypes, MPI_DOUBLE, 0, world);
  MPI_Bcast(&poisson[1], atom->nbondtypes, MPI_DOUBLE, 0, world);
  MPI_Bcast(&density[1], atom->nbondtypes, MPI_DOUBLE, 0, world);

  for (int i = 1; i <= atom->nbondtypes; i++) setflag[i] = 1;
}

/* ----------------------------------------------------------------------
   proc 0 writes to data file
------------------------------------------------------------------------- */

void BondBPMCBM::write_data(FILE *fp)
{
  for (int i = 1; i <= atom->nbondtypes; i++) {
    if (density[i] > 0.0)
      utils::print(fp, "{} {} {} {}\n", i, youngs[i], poisson[i], density[i]);
    else
      utils::print(fp, "{} {} {}\n", i, youngs[i], poisson[i]);
  }
}

/* ----------------------------------------------------------------------
   bond force of Eq. 14 (3d paper) on atom i from its bond with atom j,
   using the stresses of the last force computation (so only valid on a
   timestep where forces were computed, e.g. from compute bond/local).
   The force is not central: fforce is its component along the bond
   (force on i = fforce * (x_i - x_j) for that component), the full vector
   is returned in svector[1-3], svector[0] is the reference length.
   The energy belongs to atoms (Omega_i Psi_i), so the bond energy is 0.
------------------------------------------------------------------------- */

double BondBPMCBM::single(int type, double rsq, int i, int j, double &fforce)
{
  fforce = 0.0;
  for (int k = 0; k < 4; k++) svector[k] = 0.0;
  if (type <= 0) return 0.0;

  if ((stress_step != update->ntimestep) || (i >= nmax) || (j >= nmax))
    error->one(FLERR,
               "Bond style bpm/cbm can only report bond forces on a timestep where forces were "
               "computed");

  tagint *tag = atom->tag;
  int m = -1;
  for (int n = 0; n < atom->num_bond[i]; n++)
    if (atom->bond_atom[i][n] == tag[j]) m = n;
  if (m < 0)
    error->one(FLERR, "Bond style bpm/cbm: bond between atoms {} and {} not found", tag[i], tag[j]);

  double zlohi[3], zhilo[3];
  for (int k = 0; k < 3; k++) {
    zlohi[k] = fix_bond_history->get_atom_value(i, m, ZETA_LOHI + k);
    zhilo[k] = fix_bond_history->get_atom_value(i, m, ZETA_HILO + k);
  }
  const int lo = (tag[i] < tag[j]);
  const double r0 = fix_bond_history->get_atom_value(i, m, R0);
  double fb[3], del[3];
  const double *zij = lo ? zlohi : zhilo;
  const double *zji = lo ? zhilo : zlohi;
  bond_force(stress[i], stress[j], zij, zji, fb);

  // callers like compute bond/local may pass any periodic image of atom j;
  // closest_image() only searches the images after the one it is given

  if (damp_beta > 0.0) {
    const int jc = domain->closest_image(i, atom->map(tag[j]));
    add_damping(damp_coeff, (damp_length > 0.0) ? damp_length : r0, atom->x[i], atom->x[jc],
                atom->v[i], atom->v[jc], cofac[i], cofac[jc], zij, zji, fb);
  }

  MathExtra::sub3(atom->x[i], atom->x[j], del);
  domain->minimum_image(FLERR, del);
  if (rsq > 0.0) fforce = MathExtra::dot3(fb, del) / rsq;

  svector[0] = r0;
  svector[1] = fb[0];
  svector[2] = fb[1];
  svector[3] = fb[2];
  return 0.0;
}

/* ---------------------------------------------------------------------- */

int BondBPMCBM::pack_forward_comm(int n, int *list, double *buf, int /*pbc_flag*/, int * /*pbc*/)
{
  const int damp = (damp_beta > 0.0);
  int m = 0;
  for (int ii = 0; ii < n; ii++) {
    const int i = list[ii];
    for (int k = 0; k < 9; k++) buf[m++] = stress[i][k];
    if (damp)
      for (int k = 0; k < 9; k++) buf[m++] = cofac[i][k];
  }
  return m;
}

/* ---------------------------------------------------------------------- */

void BondBPMCBM::unpack_forward_comm(int n, int first, double *buf)
{
  const int damp = (damp_beta > 0.0);
  int m = 0;
  const int last = first + n;
  for (int i = first; i < last; i++) {
    for (int k = 0; k < 9; k++) stress[i][k] = buf[m++];
    if (damp)
      for (int k = 0; k < 9; k++) cofac[i][k] = buf[m++];
  }
}

/* ---------------------------------------------------------------------- */

double BondBPMCBM::memory_usage()
{
  double bytes = Bond::memory_usage();
  bytes += (double) 9 * nmax * sizeof(double);    // stress
  if (cofac) bytes += (double) 9 * nmax * sizeof(double);
  return bytes;
}
