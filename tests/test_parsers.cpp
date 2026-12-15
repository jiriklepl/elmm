#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "config/conf_parser.hpp"
#include "test_util.hpp"

namespace elmm::conf {

TEST_CASE("tree objects: nesting, arrays, comments", "[parser]") {
  const auto objs = parse_tree_string(R"(
    ! a comment
    bc(
      sides=[w,e,s,n],   # trailing comment
      type=periodic,
    )
    ic(inlet_type=turbulent,
       stg=(profile="constant", u_star=0.377, Uinlet=[1,0,0], stress=[4.9,3.4,1.8,0,-1,0])
    )
    vtk_frame_domain(label = "z", flags = (Pr=1), position = 0.25)
  )");
  REQUIRE(objs.size() == 3);
  CHECK(objs[0].name == "bc");
  REQUIRE(objs[0].find("sides"));
  CHECK(split_list(objs[0].find("sides")->value) == std::vector<std::string>{"w", "e", "s", "n"});
  CHECK(objs[0].find("type")->value == "periodic");
  const TreeField* stg = objs[1].find("stg");
  REQUIRE(stg);
  REQUIRE(stg->is_object());
  const TreeObject& o = stg->nested.front();
  CHECK(o.find("profile")->value == "constant");
  CHECK(parse_real(o.find("u_star")->value) == 0.377);
  CHECK(split_list(o.find("stress")->value).size() == 6);
  CHECK(objs[2].find("label")->value == "z");
  CHECK(objs[2].find("flags")->nested.front().find("Pr")->value == "1");
  CHECK(objs[2].find("Position") == nullptr);  // field names are case sensitive, as in ELMM
}

TEST_CASE("a field reader rejects the fields it neither read nor ignored", "[parser]") {
  using Catch::Matchers::ContainsSubstring;
  const auto objs = parse_tree_string("obj(a = 1, b = 2, c = 3, a = 4)\nouter(flags = (x = 1, y = 2))");
  const TreeObject& o = objs[0];
  SECTION("every field read or ignored") {
    CHECK_NOTHROW(read_fields(o, "f.conf", [](FieldReader& r) {
      CHECK(r.read("a")->value == "4");  // of repeated fields the last one counts, as in ELMM
      r.read("b", [](const TreeField& f) { CHECK(f.value == "2"); });
      r.ignore("c");
    }));
  }
  SECTION("a presence check does not count as reading") {
    CHECK_THROWS_WITH(read_fields(o, "f.conf",
                                  [](FieldReader& r) {
                                    CHECK(r.has("c"));
                                    CHECK_FALSE(r.has("d"));
                                    (void)r.read("a");
                                    (void)r.read("b");
                                  }),
                      "unknown or unsupported field 'c' in obj() in f.conf");
  }
  SECTION("reading a field marks every field of its name") {
    CHECK_THROWS_WITH(read_fields(o, "f.conf", [](FieldReader& r) { (void)r.read("a"); }),
                      ContainsSubstring("field 'b'"));
  }
  SECTION("an absent field is no error") {
    CHECK_NOTHROW(read_fields(o, "f.conf", [](FieldReader& r) {
      CHECK(r.read("missing") == nullptr);
      for (const char* k : {"a", "b", "c"}) r.ignore(k);
    }));
  }
  SECTION("nested objects are read with their own reader") {
    CHECK_THROWS_WITH(read_fields(objs[1], "f.conf",
                                  [](FieldReader& r) {
                                    read_fields(r.read("flags")->nested.front(), "f.conf",
                                                [](FieldReader& n) { (void)n.read("x"); });
                                  }),
                      "unknown or unsupported field 'y' in () in f.conf");
  }
}

TEST_CASE("a namelist reader lists the keys it neither read nor ignored", "[parser]") {
  NamelistReader nml({{"store%u", "1"}, {"store%v", "0"}, {"display%ustar", "1"}, {"store%w", "2"}});
  CHECK(*nml.read("store%u") == "1");
  CHECK(nml.read("store%absent") == nullptr);
  CHECK(*nml.read("display%ustar") == "1");
  int w = 0;
  nml.read("store%w", [&](const std::string& v) { w = int(parse_int(v)); });
  CHECK(w == 2);
  CHECK(nml.unread() == std::vector<std::string>{"store%v"});
}

TEST_CASE("scalar conversions follow Fortran list-directed rules", "[parser]") {
  CHECK(parse_real("1E-7") == 1e-7);
  CHECK(parse_real("2.5d0") == 2.5);
  CHECK(parse_logical("T"));
  CHECK(parse_logical(".true."));
  CHECK_FALSE(parse_logical("F"));
  CHECK_FALSE(parse_logical("false"));
  CHECK(parse_logical("1"));
  CHECK(parse_int(" 42 ") == 42);
}

TEST_CASE("malformed values and files are rejected", "[parser]") {
  // like a Fortran read: the whole item must be a number
  CHECK_THROWS(parse_real("1.5x"));
  CHECK_THROWS(parse_real(""));
  CHECK_THROWS(parse_real("nan"));
  CHECK_THROWS(parse_real("inf"));
  CHECK_THROWS(parse_int("3.5"));
  CHECK_THROWS(parse_int("12abc"));
  CHECK_THROWS(parse_tree_string("obj(a = 'unterminated)"));
  CHECK_THROWS(parse_tree_string("obj(a = [1, 2)"));
  CHECK_THROWS(parse_tree_string("obj(a = 1"));
  const auto path = elmm::test::unique_temp_path("bad_nml.conf");
  {
    std::ofstream f(path);
    f << "&output\n  store%avg_U\n/\n";
  }
  CHECK_THROWS(parse_namelist_file(path.string(), "output"));
  std::filesystem::remove(path);
}

TEST_CASE("get files skip two lines per value", "[parser]") {
  const auto path = elmm::test::unique_temp_path("get.conf");
  {
    std::ofstream f(path);
    f << "!first\n!\n4\n!second\n!\n1.5   extra\n!third\n!\nT\n";
  }
  GetFile g(path.string());
  CHECK(g.next_int() == 4);
  CHECK(g.next_real() == 1.5);
  CHECK(g.next_logical());
  std::filesystem::remove(path);
}

TEST_CASE("namelists", "[parser]") {
  const auto path = elmm::test::unique_temp_path("nml.conf");
  {
    std::ofstream f(path);
    f << "&output\n  store%avg_U = 3  ! comment\n\n  store%out_Prtype = 1\n/\n";
  }
  const auto kv = parse_namelist_file(path.string(), "output");
  CHECK(kv.at("store%avg_u") == "3");
  CHECK(kv.at("store%out_prtype") == "1");
  std::filesystem::remove(path);
}

}  // namespace elmm::conf
