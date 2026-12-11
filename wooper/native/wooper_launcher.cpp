// ============================================================================
// wooper.exe — Standalone Native C++ Launcher for Wooper AI Inference Engine
// Requires ZERO system Python installation!
// Strictly uses the private, self-contained Python runtime inside `<exe_dir>/runtime/`.
// If `<exe_dir>/runtime/python.exe` is not yet present (e.g. fresh git clone),
// automatically bootstraps an isolated embeddable Python 3.12 runtime inside
// `<exe_dir>/runtime/` without touching the user's OS or system PATH.
// ============================================================================
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <string>
#include <vector>
#include <iostream>
#include <filesystem>

namespace fs = std::filesystem;

static std::wstring get_exe_dir() {
    wchar_t buf[MAX_PATH];
    DWORD len = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    fs::path p(std::wstring(buf, len));
    return p.parent_path().wstring();
}

static int run_process(const std::wstring& cmd_line, const std::wstring& work_dir) {
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    std::wstring mutable_cmd = cmd_line;

    if (!CreateProcessW(
            nullptr,
            mutable_cmd.data(),
            nullptr,
            nullptr,
            TRUE,
            0,
            nullptr,
            work_dir.empty() ? nullptr : work_dir.c_str(),
            &si,
            &pi)) {
        std::wcerr << L"[Wooper] Failed to launch process (error " << GetLastError() << L")\n";
        return 1;
    }

    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    return static_cast<int>(exit_code);
}

static std::wstring quote_arg(const std::wstring& s) {
    if (s.find_first_of(L" \t\"") == std::wstring::npos) return s;
    std::wstring out = L"\"";
    for (wchar_t c : s) {
        if (c == L'"') out += L"\\\"";
        else out += c;
    }
    out += L"\"";
    return out;
}

static int bootstrap_private_runtime(const fs::path& root) {
    std::wcout << L"[Wooper] First-time launch: setting up private self-contained runtime...\n";
    fs::path ps1 = root / L"scripts" / L"setup_embedded_runtime.ps1";
    if (!fs::exists(ps1)) {
        std::wcerr << L"[Wooper] Missing " << ps1.wstring() << L"\n";
        return 1;
    }
    std::wstring cmd = L"powershell -NoProfile -ExecutionPolicy Bypass -File " + quote_arg(ps1.wstring());
    return run_process(cmd, root.wstring());
}

int wmain(int argc, wchar_t** argv) {
    fs::path root = get_exe_dir();
    fs::path runtime_py = root / L"runtime" / L"python.exe";

    if (!fs::exists(runtime_py)) {
        int rc = bootstrap_private_runtime(root);
        if (rc != 0 || !fs::exists(runtime_py)) {
            std::wcerr << L"[Wooper] Could not initialize private runtime.\n";
            return rc != 0 ? rc : 1;
        }
    }

    // Isolate embedded Python completely from any system/user PYTHONPATH or PYTHONHOME
    SetEnvironmentVariableW(L"PYTHONNOUSERSITE", L"1");
    SetEnvironmentVariableW(L"PYTHONHOME", nullptr);
    SetEnvironmentVariableW(L"PYTHONPATH", root.wstring().c_str());

    // Prepend private runtime & Scripts to process PATH so bundled DLLs resolve cleanly
    wchar_t old_path[32767];
    DWORD plen = GetEnvironmentVariableW(L"PATH", old_path, 32767);
    std::wstring new_path = (root / L"runtime").wstring() + L";" + (root / L"runtime" / L"Scripts").wstring();
    if (plen > 0) {
        new_path += L";" + std::wstring(old_path, plen);
    }
    SetEnvironmentVariableW(L"PATH", new_path.c_str());

    std::wstring cmd = quote_arg(runtime_py.wstring()) + L" -s -m wooper";
    for (int i = 1; i < argc; ++i) {
        cmd += L" " + quote_arg(argv[i]);
    }
    return run_process(cmd, root.wstring());
}
