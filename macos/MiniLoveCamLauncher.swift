import Cocoa
import Darwin
import Foundation

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    private var statusItem: NSStatusItem?
    private var serverProcess: Process?
    private var statusMenuItem: NSMenuItem?
    private var logFileHandle: FileHandle?

    private let projectDir: String
    private let port: Int
    private let baseURL: URL
    private let controlURL: URL
    private let stateURL: URL
    private let triggerURL: URL

    override init() {
        let env = ProcessInfo.processInfo.environment
        self.projectDir = env["MINI_LOVE_CAM_DIR"] ?? "/Users/rafiharefea/.gemini/antigravity/scratch/mini-love-cam"
        self.port = Int(env["MINI_LOVE_CAM_PORT"] ?? "8765") ?? 8765
        self.baseURL = URL(string: "http://127.0.0.1:\(self.port)")!
        self.controlURL = self.baseURL.appendingPathComponent("control")
        self.stateURL = self.baseURL.appendingPathComponent("api/state")
        self.triggerURL = self.baseURL.appendingPathComponent("api/trigger")
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApplication.shared.setActivationPolicy(.regular)
        setupMenuBar()
        Task {
            await bootstrapSession()
        }
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        NSWorkspace.shared.open(controlURL)
        return true
    }

    func applicationWillTerminate(_ notification: Notification) {
        stopManagedServer()
    }

    private func setupMenuBar() {
        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        if let button = item.button {
            if let symbol = NSImage(systemSymbolName: "heart.fill", accessibilityDescription: "MiniLoveCam") {
                symbol.isTemplate = true
                button.image = symbol
            } else {
                button.title = "♥"
            }
            button.toolTip = "MiniLoveCam"
        }

        let menu = NSMenu()
        let statusRow = NSMenuItem(title: "Status: Starting...", action: nil, keyEquivalent: "")
        statusRow.isEnabled = false
        menu.addItem(statusRow)
        statusMenuItem = statusRow

        menu.addItem(NSMenuItem.separator())
        menu.addItem(makeItem("Open Studio (/control)", action: #selector(openStudio), key: "o"))
        menu.addItem(makeItem("Test Trigger", action: #selector(triggerOverlay), key: "t"))
        menu.addItem(makeItem("Open OBS Studio", action: #selector(openOBS), key: ""))
        menu.addItem(makeItem("Restart Detector Server", action: #selector(restartServer), key: "r"))
        menu.addItem(NSMenuItem.separator())
        menu.addItem(makeItem("Quit MiniLoveCam", action: #selector(quitApp), key: "q"))

        item.menu = menu
        statusItem = item
    }

    private func makeItem(_ title: String, action: Selector, key: String) -> NSMenuItem {
        let item = NSMenuItem(title: title, action: action, keyEquivalent: key)
        item.target = self
        return item
    }

    private func setStatus(_ text: String) {
        statusMenuItem?.title = "Status: \(text)"
    }

    private func bootstrapSession() async {
        setStatus("Checking server...")
        if await isServerHealthy() {
            setStatus("Running (external server)")
            launchOBSBackground()
            NSWorkspace.shared.open(controlURL)
            return
        }

        setStatus("Starting detector...")
        if !startManagedServer() {
            setStatus("Launch failed (check MiniLoveCam.log)")
            showErrorAlert("Could not start mini-love-cam in \(projectDir). Check ~/Library/Logs/MiniLoveCam.log.")
            return
        }

        let ready = await waitForServer(timeoutSeconds: 10.0)
        if ready {
            setStatus("Running")
            launchOBSBackground()
            NSWorkspace.shared.open(controlURL)
        } else {
            setStatus("Server timeout (check log)")
            showErrorAlert("mini-love-cam did not respond on port \(port) within 10s. Check ~/Library/Logs/MiniLoveCam.log.")
        }
    }

    private func isServerHealthy() async -> Bool {
        var req = URLRequest(url: stateURL)
        req.timeoutInterval = 1.0
        do {
            let (_, response) = try await URLSession.shared.data(for: req)
            if let http = response as? HTTPURLResponse {
                return http.statusCode == 200
            }
            return false
        } catch {
            return false
        }
    }

    private func waitForServer(timeoutSeconds: TimeInterval) async -> Bool {
        let deadline = Date().addingTimeInterval(timeoutSeconds)
        while Date() < deadline {
            if await isServerHealthy() {
                return true
            }
            try? await Task.sleep(nanoseconds: 250_000_000)
        }
        return false
    }

    private func openLogHandle() -> FileHandle? {
        let fm = FileManager.default
        let logsDir = fm.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs", isDirectory: true)
        try? fm.createDirectory(at: logsDir, withIntermediateDirectories: true)
        let logURL = logsDir.appendingPathComponent("MiniLoveCam.log")
        if !fm.fileExists(atPath: logURL.path) {
            fm.createFile(atPath: logURL.path, contents: nil)
        }
        guard let handle = try? FileHandle(forWritingTo: logURL) else {
            return nil
        }
        _ = try? handle.seekToEnd()
        return handle
    }

    private func startManagedServer() -> Bool {
        stopManagedServer()

        let fm = FileManager.default
        let venvBin = URL(fileURLWithPath: projectDir).appendingPathComponent(".venv/bin/mini-love-cam").path
        let uvPath = "/Users/rafiharefea/.local/bin/uv"

        let process = Process()
        process.currentDirectoryURL = URL(fileURLWithPath: projectDir, isDirectory: true)

        var env = ProcessInfo.processInfo.environment
        let extraPath = "/Users/rafiharefea/.local/bin:/opt/homebrew/bin:/usr/local/bin"
        env["PATH"] = "\(extraPath):\(env["PATH"] ?? "/usr/bin:/bin")"
        process.environment = env

        if fm.isExecutableFile(atPath: venvBin) {
            process.executableURL = URL(fileURLWithPath: venvBin)
            process.arguments = []
        } else if fm.isExecutableFile(atPath: uvPath) {
            process.executableURL = URL(fileURLWithPath: uvPath)
            process.arguments = ["run", "mini-love-cam"]
        } else {
            process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
            process.arguments = ["uv", "run", "mini-love-cam"]
        }

        if let handle = openLogHandle() {
            logFileHandle = handle
            process.standardOutput = handle
            process.standardError = handle
        }

        do {
            try process.run()
            serverProcess = process
            return true
        } catch {
            return false
        }
    }

    private func stopManagedServer() {
        guard let proc = serverProcess else {
            try? logFileHandle?.close()
            logFileHandle = nil
            return
        }
        if proc.isRunning {
            proc.terminate()
            let deadline = Date().addingTimeInterval(2.0)
            while proc.isRunning && Date() < deadline {
                Thread.sleep(forTimeInterval: 0.05)
            }
            if proc.isRunning {
                kill(proc.processIdentifier, SIGKILL)
                proc.waitUntilExit()
            }
        }
        serverProcess = nil
        try? logFileHandle?.close()
        logFileHandle = nil
    }

    private func launchOBSBackground() {
        let obsPath = "/Applications/OBS.app"
        guard FileManager.default.fileExists(atPath: obsPath) else {
            return
        }
        let openProc = Process()
        openProc.executableURL = URL(fileURLWithPath: "/usr/bin/open")
        openProc.arguments = ["-g", "-a", obsPath, "--args", "--startvirtualcam"]
        try? openProc.run()
    }

    private func showErrorAlert(_ message: String) {
        let alert = NSAlert()
        alert.messageText = "MiniLoveCam"
        alert.informativeText = message
        alert.alertStyle = .warning
        alert.addButton(withTitle: "OK")
        alert.runModal()
    }

    @objc private func openStudio() {
        NSWorkspace.shared.open(controlURL)
    }

    @objc private func triggerOverlay() {
        Task {
            var req = URLRequest(url: triggerURL)
            req.httpMethod = "POST"
            req.timeoutInterval = 2.0
            _ = try? await URLSession.shared.data(for: req)
        }
    }

    @objc private func openOBS() {
        let obsPath = "/Applications/OBS.app"
        guard FileManager.default.fileExists(atPath: obsPath) else {
            showErrorAlert("OBS Studio was not found at /Applications/OBS.app.")
            return
        }
        NSWorkspace.shared.open(URL(fileURLWithPath: obsPath))
    }

    @objc private func restartServer() {
        Task {
            setStatus("Restarting...")
            stopManagedServer()
            if startManagedServer(), await waitForServer(timeoutSeconds: 10.0) {
                setStatus("Running")
            } else {
                setStatus("Restart failed")
            }
        }
    }

    @objc private func quitApp() {
        NSApplication.shared.terminate(nil)
    }
}

MainActor.assumeIsolated {
    let app = NSApplication.shared
    let delegate = AppDelegate()
    app.delegate = delegate
    app.run()
}
