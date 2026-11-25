# third_party/

Put the course-provided `milestone2.so` here (it is git-ignored).

It is a compiled CPython **3.10** extension exposing `Policy_Milestone2`, the
reference bot used as the main benchmark. It fails to import on Python 3.12
(`undefined symbol: _Py_PackageContext`), which is why the conda env pins 3.10.

The original copy lives at `D:\ludo_reinforcement_learning\Project_With_Renderer\milestone2.so`
on the training PC. Alternatively point `LUDO_MILESTONE2_DIR` at the folder holding it.
