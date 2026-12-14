#!/usr/bin/env bash
# Builds the Fortran reference ELMM (serial OpenMP build, like src/make_release)
# with its bundled PoisFFT sources, without SCons.
#
# Usage: build_elmm_reference.sh --elmm DIR --poisfft DIR --out DIR
#                                [--precision sp|dp] [--fast] [--jobs N] [--cgal DIR]
#   --fast  the flags of ELMM's own release build, src/make_release
#           (scons lto=yes fast=yes openmp=yes customSB=yes):
#             Fortran and link: -O5 -ffast-math -fno-protect-parens -funroll-loops
#                               -march=native -mtune=native -fopenmp -flto -fbacktrace -g
#             C:                -O3 -fopenmp -flto
#           default: -O3 -march=native -mtune=native, without -ffast-math and LTO
#                    (for comparisons at rounding level)
# --cgal DIR  builds the CGAL interface (scons cgal=yes: polyhedral obstacles from OFF
#             files) against the CGAL headers in DIR/include, instead of the dummy module.
# The per-file exceptions of the SConstruct are kept. Sources are compiled
# unchanged; only if the compiler rejects geometricshapes.f90 (gfortran >= 15),
# a copy with three functions declared impure is used.
# Needs gfortran, gcc, FFTW (single, double, OpenMP), BLAS and LAPACK; extra
# library directories can be given in LIBRARY_PATH.
set -euo pipefail

elmm="" poisfft="" out="" precision=sp fast=0 jobs="$(nproc)" cgal=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --elmm) elmm="$2"; shift 2 ;;
        --poisfft) poisfft="$2"; shift 2 ;;
        --out) out="$2"; shift 2 ;;
        --precision) precision="$2"; shift 2 ;;
        --fast) fast=1; shift ;;
        --jobs) jobs="$2"; shift 2 ;;
        --cgal) cgal="$2"; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
[[ -d "$elmm/src" && -d "$poisfft/src" && -n "$out" ]] || { echo "need --elmm, --poisfft and --out" >&2; exit 2; }
[[ "$precision" == sp || "$precision" == dp ]] || { echo "precision must be sp or dp" >&2; exit 2; }

FC="${FC:-gfortran}"
CC="${CC:-gcc}"
# The command lines below are those that `scons -n lto=yes fast=yes openmp=yes
# customSB=yes` prints for ELMM's SConstruct (with -flto=auto for -flto=<cpus>).
if (( fast )); then
    # -O5 is the SConstruct's spelling; GCC reads every level above 3 as -O3
    opt=(-O5 -ffast-math -fno-protect-parens -funroll-loops -march=native -mtune=native -fopenmp -flto=auto)
    cflags=(-O3 -fopenmp -flto=auto)
else
    opt=(-O3 -march=native -mtune=native -fopenmp)
    cflags=(-O3 -fopenmp)
fi
if (( fast )) && [[ "$("$FC" -dumpversion | cut -d. -f1)" != "$("$CC" -dumpversion | cut -d. -f1)" ]]; then
    # link-time optimization cannot mix the formats of two GCC versions
    echo "note: $CC and $FC are different GCC versions; the two C sources are compiled without -flto" >&2
    cflags=(-O3 -fopenmp)
fi
prec=()
[[ "$precision" == dp ]] && prec=(-DDPREC)
flags=(-cpp "${opt[@]}" "${prec[@]}" -fbacktrace -g -DCUSTOMSB)
cflags+=("${prec[@]}")

mkdir -p "$out/obj"
obj="$(cd "$out/obj" && pwd)"
flags+=("-J$obj" "-I$obj")
src="$(cd "$elmm/src" && pwd)"
psrc="$(cd "$poisfft/src" && pwd)"

compile() {  # compile one unit; prints nothing on success
    local f=$1
    case "$f" in
        P_*) "$FC" "${flags[@]}" -c "$psrc/${f#P_}.f90" -o "$obj/$f.o" ;;
        rng_par_zig_c) "$CC" "${cflags[@]}" -c "$src/rng_par_zig_c.c" -o "$obj/$f.o" ;;
        pthreads_c) "$CC" "${cflags[@]}" -c "$src/pthreads.c" -o "$obj/$f.o" ;;
        lapack) "$FC" "${flags[@]}" -c "$src/lapack.f" -o "$obj/$f.o" ;;
        alternate_ieee_isnan)  # the SConstruct drops -O*, -flto* and -ffast-math for this one
            local plain=()
            mapfile -t plain < <(printf '%s\n' "${flags[@]}" | grep -v -e '^-O' -e '^-flto' -e '^-ffast-math')
            "$FC" "${plain[@]}" -c "$src/$f.f90" -o "$obj/$f.o" ;;
        geometricshapes)  # gfortran >= 15 rejects polymorphic results of pure functions (unused here)
            "$FC" "${flags[@]}" -c "$src/$f.f90" -o "$obj/$f.o" && return 0
            sed -E 's/^  elemental function (Translation_Init|Scaling_Init|LinearTransform_Init)/  impure elemental function \1/' \
                "$src/$f.f90" > "$obj/${f}_patched.f90"
            "$FC" "${flags[@]}" -c "$obj/${f}_patched.f90" -o "$obj/$f.o" && touch "$obj/$f.patched" ;;
        emptySB) "$FC" "${flags[@]}" -c "$src/../custom/emptySB.f90" -o "$obj/$f.o" ;;
        cgal_polyhedra_cc)  # as in the SConstruct (with cgal=yes)
            "${CXX:-c++}" -O3 -frounding-math -std=c++17 -I"$cgal/include" -c "$src/cgal_polyhedra.cc" -o "$obj/$f.o" ;;
        momentum_diffusion) "$FC" "${flags[@]}" -ffree-line-length-0 -c "$src/$f.f90" -o "$obj/$f.o" ;;
        *) "$FC" "${flags[@]}" -c "$src/$f.f90" -o "$obj/$f.o" ;;
    esac
}
units=(P_customfftw3 P_precisions P_parameters P_fft P_poisfft P_main
       dummy_par parameters numerical_operators rng_par_zig rng_par_zig_c stop lapack interpolation strings
       lists alternate_ieee_isnan endianness freeunit arrayutilities tiling simplevtk limiters multigrid
       multigrid2d large_scale_processes radiation diabatic_processes solarradiation wallmodels volumesources
       areasources linesources pointsources puffs dummy_cgal_polyhedra elevationmodels geometricshapes
       geometricshapes2d solidbodies immersedboundary turbinlet boundaries scalarboundaries scalar_advection
       scalar_diffusion scalars filters subgrid_mixedtimescale subgrid pthreads_c pthreads frames_common frames
       output_helpers vtkframes surfacemapframes vertical_profiles outputs poisson pressure initial advection
       linearforcing sponge water_thermodynamics buoyant_gases dynamics advection_variable_z momentum_diffusion
       tsteps main emptySB)
if [[ -n "$cgal" ]]; then
    [[ -d "$cgal/include/CGAL" ]] || { echo "no CGAL headers in $cgal/include" >&2; exit 2; }
    units=("${units[@]/dummy_cgal_polyhedra/cgal_polyhedra}" cgal_polyhedra_cc)
fi

# Module dependencies are resolved by compiling in passes: a unit whose modules
# are not built yet fails and is retried in the next pass.
pending=("${units[@]}")
for pass in $(seq 1 20); do
    failed=()
    running=0
    for f in "${pending[@]}"; do
        { compile "$f" > "$obj/$f.log" 2>&1 || echo "$f" >> "$obj/failed.$pass"; } &
        if (( ++running >= jobs )); then
            wait -n || true
            running=$((running - 1))
        fi
    done
    wait
    if [[ -f "$obj/failed.$pass" ]]; then
        mapfile -t failed < "$obj/failed.$pass"
        rm -f "$obj/failed.$pass"
    fi
    (( ${#failed[@]} == 0 )) && break
    if (( ${#failed[@]} == ${#pending[@]} )); then
        echo "build failed; units: ${failed[*]}" >&2
        for f in "${failed[@]}"; do grep -m3 -i error "$obj/$f.log" >&2 || true; done
        exit 1
    fi
    pending=("${failed[@]}")
done
if (( ${#failed[@]} > 0 )); then
    echo "build failed after 20 passes; units: ${failed[*]}" >&2
    exit 1
fi

objs=()
for f in "${units[@]}"; do objs+=("$obj/$f.o"); done
"$FC" "${opt[@]}" "${objs[@]}" -lblas -llapack -lfftw3_omp -lfftw3f_omp -lfftw3 -lfftw3f -lpthread -lstdc++ \
    ${cgal:+-lgmp -lmpfr} \
    -o "$out/ELMM"
echo "built $out/ELMM ($precision$( (( fast )) && echo ', release flags')$(
    [[ -f "$obj/geometricshapes.patched" ]] && echo ', geometricshapes.f90 patched for this compiler'))"
