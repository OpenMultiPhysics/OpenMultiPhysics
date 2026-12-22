/* Generates daq_libhdf5.h5 with the HDF Group reference library (libhdf5 2.2.0).
 * Build and run:  h5cc gen_daq_libhdf5.c -o gen_h5 && ./gen_h5 daq_libhdf5.h5 earliest
 * `earliest` restricts the file format to the oldest layout (superblock v0, symbol-table groups, v1 object headers,
 * v1 chunk B-trees, v1 attribute messages: what libhdf5 1.8 and h5py wrote by default); `default` leaves the library
 * default of the 2.x series (superblock v2, v2 object headers, link messages) and writes only one dataset. */
#include <hdf5.h>
#include <stdint.h>
#include <string.h>

static void attr_str(hid_t obj, const char *name, const char *val) {
  hid_t t = H5Tcopy(H5T_C_S1);
  H5Tset_size(t, strlen(val) + 1);
  hid_t s = H5Screate(H5S_SCALAR);
  hid_t a = H5Acreate2(obj, name, t, s, H5P_DEFAULT, H5P_DEFAULT);
  H5Awrite(a, t, val);
  H5Aclose(a); H5Sclose(s); H5Tclose(t);
}
static void attr_vlen_str(hid_t obj, const char *name, const char *val) {
  hid_t t = H5Tcopy(H5T_C_S1);
  H5Tset_size(t, H5T_VARIABLE);
  H5Tset_cset(t, H5T_CSET_UTF8);
  hid_t s = H5Screate(H5S_SCALAR);
  hid_t a = H5Acreate2(obj, name, t, s, H5P_DEFAULT, H5P_DEFAULT);
  H5Awrite(a, t, &val);
  H5Aclose(a); H5Sclose(s); H5Tclose(t);
}
static void attr_scalar(hid_t obj, const char *name, hid_t ftype, hid_t mtype, const void *v) {
  hid_t s = H5Screate(H5S_SCALAR);
  hid_t a = H5Acreate2(obj, name, ftype, s, H5P_DEFAULT, H5P_DEFAULT);
  H5Awrite(a, mtype, v);
  H5Aclose(a); H5Sclose(s);
}
static hid_t dset(hid_t g, const char *name, hid_t ftype, hid_t mtype, int rank, const hsize_t *dims,
                  const void *data, hid_t dcpl) {
  hid_t s = H5Screate_simple(rank, dims, NULL);
  hid_t d = H5Dcreate2(g, name, ftype, s, H5P_DEFAULT, dcpl, H5P_DEFAULT);
  H5Dwrite(d, mtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, data);
  H5Sclose(s);
  return d;
}

int main(int argc, char **argv) {
  hid_t fapl = H5P_DEFAULT;
  if (argc > 2 && strcmp(argv[2], "earliest") == 0) {
    fapl = H5Pcreate(H5P_FILE_ACCESS);
    H5Pset_libver_bounds(fapl, H5F_LIBVER_EARLIEST, H5F_LIBVER_LATEST);
  }
  hid_t f = H5Fcreate(argv[1], H5F_ACC_TRUNC, H5P_DEFAULT, fapl);
  if (fapl == H5P_DEFAULT) {
    double one[3] = {1.0, 2.0, 3.0};
    hsize_t n3 = 3;
    hid_t d0 = dset(f, "x", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 1, &n3, one, H5P_DEFAULT);
    H5Dclose(d0);
    H5Fclose(f);
    return 0;
  }

  /* /bench : waveform attributes on the datasets */
  hid_t g = H5Gcreate2(f, "bench", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  double force[5] = {10.0, 12.5, 15.0, 17.5, 20.0};
  hsize_t d5 = 5;
  hid_t d = dset(g, "force", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 1, &d5, force, H5P_DEFAULT);
  attr_str(d, "units", "N");
  double inc = 0.002, off = -0.004;
  attr_scalar(d, "wf_increment", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, &inc);
  attr_scalar(d, "wf_start_offset", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, &off);
  H5Dclose(d);
  int32_t rpm[5] = {1000, -1500, 2000, -2500, 3000};
  d = dset(g, "rpm", H5T_STD_I32LE, H5T_NATIVE_INT32, 1, &d5, rpm, H5P_DEFAULT);
  attr_str(d, "unit_string", "rpm");
  int64_t si = 1;
  int32_t st = 10;
  attr_scalar(d, "sample_interval", H5T_STD_I64LE, H5T_NATIVE_INT64, &si);
  attr_scalar(d, "start_time", H5T_STD_I32LE, H5T_NATIVE_INT32, &st);
  H5Dclose(d);
  uint8_t status[5] = {0, 1, 1, 0, 255};
  d = dset(g, "status", H5T_STD_U8LE, H5T_NATIVE_UINT8, 1, &d5, status, H5P_DEFAULT);
  H5Dclose(d);
  H5Gclose(g);

  /* /grp_attr : timing attributes on the group */
  g = H5Gcreate2(f, "grp_attr", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  double ginc = 0.5, gt0 = 100.0;
  attr_scalar(g, "wf_increment", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, &ginc);
  attr_scalar(g, "start_time", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, &gt0);
  float volt[4] = {0.25f, 0.5f, -0.75f, 1.5f};
  hsize_t d4 = 4;
  d = dset(g, "volt", H5T_IEEE_F32LE, H5T_NATIVE_FLOAT, 1, &d4, volt, H5P_DEFAULT);
  attr_str(d, "unit", "V");
  H5Dclose(d);
  int64_t ticks[4] = {-4000000000LL, 0, 4000000000LL, 9007199254740992LL};
  d = dset(g, "ticks", H5T_STD_I64LE, H5T_NATIVE_INT64, 1, &d4, ticks, H5P_DEFAULT);
  H5Dclose(d);
  H5Gclose(g);

  /* /log : explicit time dataset, chunked + shuffle + deflate dataset */
  g = H5Gcreate2(f, "log", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  double tt[4] = {0.0, 0.1, 0.3, 0.6};
  d = dset(g, "time", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 1, &d4, tt, H5P_DEFAULT);
  attr_str(d, "unit", "s");
  H5Dclose(d);
  double temp[4] = {20.0, 21.0, 23.0, 26.0};
  hid_t dcpl = H5Pcreate(H5P_DATASET_CREATE);
  hsize_t ch = 2;
  H5Pset_chunk(dcpl, 1, &ch);
  H5Pset_shuffle(dcpl);
  H5Pset_deflate(dcpl, 6);
  d = dset(g, "temp", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 1, &d4, temp, dcpl);
  attr_str(d, "units", "degC");
  H5Dclose(d);
  H5Pclose(dcpl);
  H5Gclose(g);

  /* /skip : datasets the reader cannot turn into channels, plus one good one */
  g = H5Gcreate2(f, "skip", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  hsize_t d3 = 3;
  int32_t be[3] = {1, 2, 3};
  d = dset(g, "be32", H5T_STD_I32BE, H5T_NATIVE_INT32, 1, &d3, be, H5P_DEFAULT);
  H5Dclose(d);
  int16_t i16[3] = {1, 2, 3};
  d = dset(g, "i16", H5T_STD_I16LE, H5T_NATIVE_INT16, 1, &d3, i16, H5P_DEFAULT);
  H5Dclose(d);
  double mat[6] = {1, 2, 3, 4, 5, 6};
  hsize_t d23[2] = {2, 3};
  d = dset(g, "mat", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 2, d23, mat, H5P_DEFAULT);
  H5Dclose(d);
  hid_t st4 = H5Tcopy(H5T_C_S1);
  H5Tset_size(st4, 4);
  char text[2][4] = {"ab", "cd"};
  hsize_t d2 = 2;
  d = dset(g, "text", st4, st4, 1, &d2, text, H5P_DEFAULT);
  H5Dclose(d);
  H5Tclose(st4);
  double good[2] = {1.0, 2.0};
  d = dset(g, "good", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 1, &d2, good, H5P_DEFAULT);
  H5Dclose(d);
  H5Gclose(g);

  /* /vlen_unit : a variable-length UTF-8 string attribute, the way h5py stores a Python str attribute */
  g = H5Gcreate2(f, "vlen_unit", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  double vv[3] = {1.5, 2.5, 3.5};
  hsize_t d3b = 3;
  d = dset(g, "v", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 1, &d3b, vv, H5P_DEFAULT);
  attr_vlen_str(d, "unit", "V");
  H5Dclose(d);
  H5Gclose(g);

  H5Fclose(f);
  return 0;
}
