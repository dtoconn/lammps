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
   bpm/delaunay: bonds (and optionally tetrahedra or triangles) from the
   Delaunay triangulation of a cloud of atoms, trimmed with an alpha shape.
   Based on create_bonds delaunay by Joel Clemmer (Sandia).
------------------------------------------------------------------------- */

#include "bpm_delaunay.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "fix_store_tets.h"
#include "force.h"
#include "group.h"
#include "modify.h"
#include "neighbor.h"
#include "special.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <vector>

#ifdef LMP_CGAL
#include <boost/mpl/if.hpp>

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>

#include <CGAL/Alpha_shape_2.h>
#include <CGAL/Alpha_shape_3.h>
#include <CGAL/Alpha_shape_vertex_base_2.h>
#include <CGAL/Alpha_shape_vertex_base_3.h>

#include <CGAL/Delaunay_triangulation_2.h>
#include <CGAL/Delaunay_triangulation_3.h>
#include <CGAL/Triangulation_vertex_base_with_info_2.h>
#include <CGAL/Triangulation_vertex_base_with_info_3.h>

// Exact geometric predicates make the triangulation robust and uniquely defined
// for degenerate input such as perfect lattices (with inexact predicates CGAL can
// fail or never finish), and exact alpha comparisons (Tag_true) classify cells
// whose circumradius ties with alpha identically on every processor.

typedef CGAL::Exact_predicates_inexact_constructions_kernel K;
typedef K::Point_2 Point2;
typedef K::Point_3 Point3;

typedef CGAL::Triangulation_vertex_base_with_info_2<int, K> VbI2;
typedef CGAL::Alpha_shape_vertex_base_2<K, VbI2, CGAL::Tag_true> Vb2;
typedef CGAL::Alpha_shape_face_base_2<K, CGAL::Default, CGAL::Tag_true> Fb2;
typedef CGAL::Triangulation_data_structure_2<Vb2, Fb2> Tds2;
typedef CGAL::Delaunay_triangulation_2<K, Tds2> Delaunay2;
typedef CGAL::Alpha_shape_2<Delaunay2, CGAL::Tag_true> Alpha_shape2;

typedef CGAL::Triangulation_vertex_base_with_info_3<int, K> VbI3;
typedef CGAL::Alpha_shape_vertex_base_3<K, VbI3, CGAL::Tag_true> Vb3;
typedef CGAL::Alpha_shape_cell_base_3<K, CGAL::Default, CGAL::Tag_true> Cb3;
typedef CGAL::Triangulation_data_structure_3<Vb3, Cb3> Tds3;
typedef CGAL::Delaunay_triangulation_3<K, Tds3> Delaunay3;
typedef CGAL::Alpha_shape_3<Delaunay3, CGAL::Tag_true> Alpha_shape3;
#endif

using namespace LAMMPS_NS;

#ifdef LMP_CGAL
/* ----------------------------------------------------------------------
   hashes for the consistency checks
------------------------------------------------------------------------- */

static uint64_t mix64(uint64_t z)
{
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

// unordered pair of atom IDs
static uint64_t pair_hash(tagint a, tagint b)
{
  const auto lo = (uint64_t) MIN(a, b);
  const auto hi = (uint64_t) MAX(a, b);
  return mix64(lo * 0x9E3779B97F4A7C15ULL + hi);
}

// element with sorted atom IDs t[0..n-1], seen from its k-th atom
static uint64_t element_hash(const tagint *t, int n, int k)
{
  uint64_t z = 0x2545F4914F6CDD1DULL * (uint64_t) (k + 1);
  for (int v = 0; v < n; v++) z = mix64(z ^ (uint64_t) t[v]);
  return z;
}

// true if the XOR of x over all processors is zero, using only MPI_SUM:
// the XOR has bit b set if an odd number of processors have bit b set

static bool xor_is_zero(uint64_t x, MPI_Comm world)
{
  int bits[64], sums[64];
  for (int b = 0; b < 64; b++) bits[b] = (int) ((x >> b) & 1);
  MPI_Allreduce(bits, sums, 64, MPI_INT, MPI_SUM, world);
  for (int b = 0; b < 64; b++)
    if (sums[b] & 1) return false;
  return true;
}
#endif

/* ---------------------------------------------------------------------- */

BPMDelaunay::BPMDelaunay(LAMMPS *_lmp) :
    Command(_lmp), igroup(0), groupbit(0), btype(0), specialflag(1), alpha(0.0), fix_tets(nullptr)
{
}

/* ----------------------------------------------------------------------
   bpm/delaunay group-ID btype alpha keyword value ...
     alpha       = keep only the cells of the alpha shape with squared circumradius
                   <= alpha, so no bond is longer than 2 sqrt(alpha)
     tets fix-ID = store the tetrahedra (triangles in 2d) in fix store/tets
     special yes/no = rebuild the special neighbor lists (default yes)
------------------------------------------------------------------------- */

void BPMDelaunay::command(int narg, char **arg)
{
  if (domain->box_exist == 0)
    error->all(FLERR,
               "Bpm/delaunay command before simulation box is defined" + utils::errorurl(33));
  if (atom->tag_enable == 0) error->all(FLERR, "Cannot use bpm/delaunay unless atoms have IDs");
  if (atom->molecular != Atom::MOLECULAR)
    error->all(FLERR, "Cannot use bpm/delaunay with non-molecular system");
  if (narg < 3) utils::missing_cmd_args(FLERR, "bpm/delaunay", error);

  groupbit = group->get_bitmask_by_id(FLERR, arg[0], "bpm/delaunay");
  igroup = group->find(arg[0]);
  btype = utils::inumeric(FLERR, arg[1], false, lmp);
  if ((btype <= 0) || (btype > atom->nbondtypes))
    error->all(FLERR, 1, "Invalid bond type {} in bpm/delaunay command", btype);
  alpha = utils::numeric(FLERR, arg[2], false, lmp);
  if (alpha <= 0.0) error->all(FLERR, 2, "Bpm/delaunay alpha must be > 0");

  int iarg = 3;
  while (iarg < narg) {
    if (strcmp(arg[iarg], "tets") == 0) {
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "bpm/delaunay tets", error);
      auto *ifix = modify->get_fix_by_id(arg[iarg + 1]);
      fix_tets = dynamic_cast<FixStoreTets *>(ifix);
      if (!fix_tets)
        error->all(FLERR, iarg + 1, "Bpm/delaunay tets requires a fix store/tets, {} is not one",
                   arg[iarg + 1]);
      iarg += 2;
    } else if (strcmp(arg[iarg], "special") == 0) {
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "bpm/delaunay special", error);
      specialflag = utils::logical(FLERR, arg[iarg + 1], false, lmp);
      iarg += 2;
    } else {
      error->all(FLERR, iarg, "Unknown bpm/delaunay keyword {}", arg[iarg]);
    }
  }

#ifdef LMP_CGAL
  triangulate();
#else
  error->all(FLERR, "Bpm/delaunay requires LAMMPS to be built with CGAL support");
#endif

  if (specialflag) {
    Special special(lmp);
    special.build();
  }
}

/* ---------------------------------------------------------------------- */

void BPMDelaunay::triangulate()
{
#ifdef LMP_CGAL
  bigint nbonds_previous = atom->nbonds;

  // init entire system since comm->borders and neighbor->build is done
  // comm::init needs neighbor::init needs pair::init needs kspace::init, etc

  lmp->init();

  // setup domain, communication and neighboring, acquire ghosts

  if (domain->triclinic) domain->x2lamda(atom->nlocal);
  domain->pbc();
  domain->reset_box();
  comm->setup();
  if (neighbor->style) neighbor->setup_bins();
  comm->exchange();
  comm->borders();
  if (domain->triclinic) domain->lamda2x(atom->nlocal + atom->nghost);

  // each processor triangulates its owned and ghost atoms.  A cell of the alpha
  // shape with an owned atom as a vertex has a circumsphere through that atom with
  // a diameter of at most 2 sqrt(alpha), so all processors that own one of its atoms
  // find the same cell if ghost atoms are acquired out to at least 2 sqrt(alpha).
  // The same bound limits every edge of a kept cell, i.e. every bond, to 2 sqrt(alpha).

  const int dimension = domain->dimension;
  const int ghosts = (comm->nprocs > 1) || domain->xperiodic || domain->yperiodic ||
      ((dimension == 3) && domain->zperiodic);
  if (ghosts) {
    double cut = comm->cutghost[0];
    if (domain->triclinic) {
      const double *h_inv = domain->h_inv;
      cut /= sqrt(h_inv[0] * h_inv[0] + h_inv[5] * h_inv[5] + h_inv[4] * h_inv[4]);
    }
    if (2.0 * sqrt(alpha) > cut)
      error->all(FLERR,
                 "Bpm/delaunay with alpha {} requires a communication cutoff of at least "
                 "2*sqrt(alpha) = {:.8g}, but it is {:.8g}; increase it with comm_modify cutoff",
                 alpha, 2.0 * sqrt(alpha), cut);
  }

  const int nlocal = atom->nlocal;
  const int ntotal = nlocal + atom->nghost;
  const int newton_bond = force->newton_bond;

  int *mask = atom->mask;
  tagint *tag = atom->tag;
  double **x = atom->x;

  // candidate bonds (owned atom i, partner ID, partner index) from the edges of the
  // kept cells (an edge shared by several cells is listed once per cell); partners
  // are mapped to their closest image, so an atom adjacent to two periodic images of
  // the same partner in a small box gets only one bond.
  // closest_image() only searches the images after the one it is given, so the
  // search starts from atom->map(), the first image.

  std::vector<std::tuple<int, tagint, int>> candidates;
  auto add_edge = [&](int i, int j) {
    if (i < nlocal && (!newton_bond || tag[i] < tag[j]))
      candidates.emplace_back(i, tag[j], domain->closest_image(i, atom->map(tag[j])));
    if (j < nlocal && (!newton_bond || tag[j] < tag[i]))
      candidates.emplace_back(j, tag[i], domain->closest_image(j, atom->map(tag[i])));
  };

  // interior cells of the alpha shape: counted by the processor owning their lowest atom ID, and stored by each of their owned atoms

  // the bonds are the edges of these cells, so every bond belongs to at least one
  // cell, and owned atoms that are a vertex of no cell get no bonds

  bigint ncell = 0;
  uint64_t check_cells = 0;
  std::vector<char> in_cell(nlocal, 0);
  auto add_cell = [&](const int *v, int nv) {
    int order[4];
    for (int k = 0; k < nv; k++) order[k] = v[k];
    std::sort(order, order + nv, [&](int a, int b) {
      return tag[a] < tag[b];
    });
    if (order[0] < nlocal) ncell++;
    for (int k = 0; k < nv; k++) {
      if (v[k] < nlocal) in_cell[v[k]] = 1;
      for (int l = k + 1; l < nv; l++) add_edge(v[k], v[l]);
    }
    if (!fix_tets) return;

    tagint sorted[4], others[3];
    for (int k = 0; k < nv; k++) sorted[k] = tag[order[k]];
    for (int k = 0; k < nv; k++) {
      if (order[k] >= nlocal) continue;
      int n = 0;
      for (int l = 0; l < nv; l++)
        if (l != k) others[n++] = sorted[l];
      fix_tets->add(order[k], others);

      // XOR of all contributions is zero iff every cell is stored by all its atoms
      check_cells ^= element_hash(sorted, nv, k);
      if (k == 0)
        for (int l = 0; l < nv; l++) check_cells ^= element_hash(sorted, nv, l);
    }
  };

  if (dimension == 2) {
    std::vector<std::pair<Point2, int>> points;
    points.reserve(ntotal);
    for (int i = 0; i < ntotal; i++)
      if (mask[i] & groupbit) points.emplace_back(Point2(x[i][0], x[i][1]), i);

    Delaunay2 dt;
    dt.insert(points.begin(), points.end());
    Alpha_shape2 as(dt);
    as.set_alpha(alpha);

    int v[3];
    for (auto fit = as.finite_faces_begin(); fit != as.finite_faces_end(); ++fit) {
      if (as.classify(fit) != Alpha_shape2::INTERIOR) continue;
      for (int k = 0; k < 3; k++) v[k] = fit->vertex(k)->info();
      add_cell(v, 3);
    }

  } else {
    std::vector<std::pair<Point3, int>> points;
    points.reserve(ntotal);
    for (int i = 0; i < ntotal; i++)
      if (mask[i] & groupbit) points.emplace_back(Point3(x[i][0], x[i][1], x[i][2]), i);

    Delaunay3 dt;
    dt.insert(points.begin(), points.end());
    Alpha_shape3 as(dt);
    as.set_alpha(alpha);

    int v[4];
    for (auto cit = as.finite_cells_begin(); cit != as.finite_cells_end(); ++cit) {
      if (as.classify(cit) != Alpha_shape3::INTERIOR) continue;
      for (int k = 0; k < 4; k++) v[k] = cit->vertex(k)->info();
      add_cell(v, 4);
    }
  }

  // add the bonds, for each atom in the order of the partner IDs so that the
  // resulting bond lists do not depend on the number of processors

  std::sort(candidates.begin(), candidates.end());
  candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());

  int *num_bond = atom->num_bond;
  int **bond_type = atom->bond_type;
  tagint **bond_atom = atom->bond_atom;
  uint64_t check_bonds = 0;
  double rsqmax = 0.0;
  for (const auto &bond : candidates) {
    const int i = std::get<0>(bond);
    const int j = std::get<2>(bond);
    const double delx = x[i][0] - x[j][0];
    const double dely = x[i][1] - x[j][1];
    const double delz = x[i][2] - x[j][2];
    rsqmax = MAX(rsqmax, delx * delx + dely * dely + delz * delz);
    if (num_bond[i] == atom->bond_per_atom)
      error->one(FLERR, "New bond exceeded bonds per atom limit of {} in bpm/delaunay for atom {}",
                 atom->bond_per_atom, tag[i]);
    bond_type[i][num_bond[i]] = btype;
    bond_atom[i][num_bond[i]] = tag[j];
    num_bond[i]++;
    check_bonds ^= pair_hash(tag[i], tag[j]);
  }

  // with newton bond off every bond must be stored by both of its atoms, so the
  // XOR over all stored bonds of a hash of their atom ID pairs cancels to zero

  if (!newton_bond && !xor_is_zero(check_bonds, world))
    error->all(FLERR,
               "Bpm/delaunay created bonds that are stored by only one of their two atoms, so "
               "processors disagree about the triangulation; increase the communication cutoff, "
               "or for a perfect lattice with periodic boundaries displace the atoms randomly "
               "by a tiny amount first");

  if (fix_tets) {
    if (!xor_is_zero(check_cells, world))
      error->all(FLERR,
                 "Bpm/delaunay created {} that are not stored by all of their atoms, so "
                 "processors disagree about the triangulation; increase the communication cutoff",
                 fix_tets->element_name());
    fix_tets->finalize();
  }

  neighbor->init();

  // recount bonds

  bigint nbonds = 0;
  for (int i = 0; i < nlocal; i++) nbonds += num_bond[i];
  MPI_Allreduce(&nbonds, &atom->nbonds, 1, MPI_LMP_BIGINT, MPI_SUM, world);
  if (!newton_bond) atom->nbonds /= 2;

  bigint nunused = 0;
  for (int i = 0; i < nlocal; i++)
    if ((mask[i] & groupbit) && !in_cell[i]) nunused++;

  bigint counts[2] = {ncell, nunused}, counts_all[2];
  MPI_Allreduce(counts, counts_all, 2, MPI_LMP_BIGINT, MPI_SUM, world);
  const bigint ncell_all = counts_all[0], nunused_all = counts_all[1];
  double rsqmax_all;
  MPI_Allreduce(&rsqmax, &rsqmax_all, 1, MPI_DOUBLE, MPI_MAX, world);
  const bigint nstored = fix_tets ? fix_tets->count() : 0;

  if (comm->me == 0) {
    const char *name = (dimension == 2) ? "triangles" : "tetrahedra";
    utils::logmesg(lmp, "Added {} bonds, new total = {}\n", atom->nbonds - nbonds_previous,
                   atom->nbonds);
    utils::logmesg(lmp,
                   "  alpha shape with alpha {} has {} {}, longest bond {:.8g} (limit {:.8g})\n",
                   alpha, ncell_all, name, sqrt(rsqmax_all), 2.0 * sqrt(alpha));
    if (fix_tets) utils::logmesg(lmp, "  fix {} now stores {} {}\n", fix_tets->id, nstored, name);
    if (nunused_all)
      error->warning(FLERR,
                     "Bpm/delaunay: {} atoms in group {} are not a corner of any of the {} and "
                     "received no bonds",
                     nunused_all, group->names[igroup], name);
  }
#endif
}
