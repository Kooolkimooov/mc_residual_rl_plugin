// Compiles exported.h's checks against tests/export_fixture/deploy.h; see CMakeLists.txt.
#include "exported.h"

int main()
{
    // 3 + 5 * 3 + 1 + 2 + 2 + 5 * 2 + 5 * 3 values in the valid fixture.
    static_assert(residual_policy::exported::observation_dim() == 48);
    return 0;
}
