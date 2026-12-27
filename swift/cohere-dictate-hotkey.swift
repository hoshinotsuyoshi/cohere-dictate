import AppKit
import Carbon
import CoreGraphics
import Darwin

// Carbon calls this handler on the application's main event loop.
private let handleHotKey: EventHandlerUPP = { _, event, context in
    guard let event = event, let context = context else {
        return OSStatus(eventNotHandledErr)
    }
    var key = EventHotKeyID()
    let status = GetEventParameter(
        event, EventParamName(kEventParamDirectObject), EventParamType(typeEventHotKeyID),
        nil, MemoryLayout<EventHotKeyID>.size, nil, &key
    )
    guard status == noErr, key.signature == HotkeyApp.signature, key.id == 1 else {
        return OSStatus(eventNotHandledErr)
    }
    let pressed = GetEventKind(event) == UInt32(kEventHotKeyPressed)
    MainActor.assumeIsolated {
        Unmanaged<HotkeyApp>.fromOpaque(context).takeUnretainedValue().hotKey(pressed: pressed)
    }
    return noErr
}

private let handleFnEvent: CGEventTapCallBack = { _, type, event, context in
    if let context = context {
        MainActor.assumeIsolated {
            Unmanaged<HotkeyApp>.fromOpaque(context).takeUnretainedValue().fnEvent(type, event: event)
        }
    }
    return Unmanaged.passUnretained(event)
}

private func drain(_ handle: FileHandle) async -> Data {
    await withCheckedContinuation { continuation in
        DispatchQueue.global(qos: .userInitiated).async {
            continuation.resume(returning: handle.readDataToEndOfFile())
        }
    }
}

@MainActor
private final class HotkeyApp: NSObject, NSApplicationDelegate {
    nonisolated static let signature: OSType = 0x4344484B // CDHK

    private enum State {
        case idle
        case recording
        case transcribing
        case cancelling
    }

    private let executable: URL
    private let fnHold: Bool
    private let streaming: Bool
    private var state = State.idle
    private var process: Process?
    private var stopInput: FileHandle?
    private var panelTimer: Timer?
    private var keyIsDown = false
    private var hotKeyRef: EventHotKeyRef?
    private var eventHandler: EventHandlerRef?
    private var fnTap: CFMachPort?
    private var fnTapSource: CFRunLoopSource?
    private var fnIsDown = false
    private var fnHoldTimer: Timer?
    private var livePreview = ""
    private let otherModifiers: CGEventFlags = [.maskCommand, .maskControl, .maskAlternate, .maskShift]
    private let statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
    private let toggleItem = NSMenuItem(
        title: "Start Recording", action: #selector(toggle), keyEquivalent: ""
    )
    private let panel = NSPanel(
        contentRect: NSRect(x: 0, y: 0, width: 330, height: 72),
        styleMask: [.titled, .fullSizeContentView, .nonactivatingPanel],
        backing: .buffered, defer: false
    )
    private let heading = NSTextField(labelWithString: "")
    private let detail = NSTextField(wrappingLabelWithString: "")

    init(executable: URL, fnHold: Bool, streaming: Bool) {
        self.executable = executable
        self.fnHold = fnHold
        self.streaming = streaming
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        let menu = NSMenu()
        menu.autoenablesItems = false
        if !fnHold {
            toggleItem.target = self
            menu.addItem(toggleItem)
            menu.addItem(.separator())
        }
        let quit = NSMenuItem(title: "Quit", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "")
        quit.target = NSApp
        menu.addItem(quit)
        statusItem.menu = menu
        updateStatus()
        configurePanel()
        if fnHold {
            installFnMonitor()
        } else {
            registerToggleHotKey()
        }
    }

    private func registerToggleHotKey() {
        var events = [UInt32(kEventHotKeyPressed), UInt32(kEventHotKeyReleased)].map {
            EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: $0)
        }
        let installStatus = InstallEventHandler(
            GetApplicationEventTarget(), handleHotKey, events.count, &events,
            Unmanaged.passUnretained(self).toOpaque(), &eventHandler
        )
        guard installStatus == noErr else {
            failStartup("Could not install the hotkey event handler (OSStatus \(installStatus)).")
        }
        let key = EventHotKeyID(signature: Self.signature, id: 1)
        let registerStatus = RegisterEventHotKey(
            UInt32(kVK_Space), UInt32(controlKey | optionKey), key,
            GetApplicationEventTarget(), 0, &hotKeyRef
        )
        guard registerStatus == noErr else {
            failStartup("Could not register Ctrl+Option+Space (OSStatus \(registerStatus)).")
        }
    }

    private func installFnMonitor() {
        let mask = (CGEventMask(1) << CGEventType.flagsChanged.rawValue)
            | (CGEventMask(1) << CGEventType.keyDown.rawValue)
        guard let tap = CGEvent.tapCreate(
            tap: .cgSessionEventTap, place: .headInsertEventTap, options: .listenOnly,
            eventsOfInterest: mask, callback: handleFnEvent,
            userInfo: Unmanaged.passUnretained(self).toOpaque()
        ) else {
            if !CGPreflightListenEventAccess() { _ = CGRequestListenEventAccess() }
            failStartup("""
                --fn-hold: Could not start monitoring the Fn key.
                In System Settings → Privacy & Security → Input Monitoring, allow your terminal app or cohere-dictate-hotkey, then restart the tool.
                If macOS asks for Accessibility access, grant it under Privacy & Security → Accessibility.
                """)
        }
        guard let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0) else {
            failStartup("--fn-hold: Could not install the Fn key event handler.")
        }
        fnTap = tap
        fnTapSource = source
        CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes)
        CGEvent.tapEnable(tap: tap, enable: true)
    }

    func applicationWillTerminate(_ notification: Notification) {
        if let hotKeyRef = hotKeyRef { UnregisterEventHotKey(hotKeyRef) }
        if let eventHandler = eventHandler { RemoveEventHandler(eventHandler) }
        fnHoldTimer?.invalidate()
        if let fnTapSource = fnTapSource { CFRunLoopRemoveSource(CFRunLoopGetMain(), fnTapSource, .commonModes) }
        if let fnTap = fnTap { CFMachPortInvalidate(fnTap) }
        if let process = process, process.isRunning { process.terminate() }
        try? stopInput?.close()
    }

    func hotKey(pressed: Bool) {
        if pressed && !keyIsDown { toggle() }
        keyIsDown = pressed
    }

    func fnEvent(_ type: CGEventType, event: CGEvent) {
        switch type {
        case .tapDisabledByTimeout, .tapDisabledByUserInput:
            fnIsDown = false
            cancelFnHold()
            if let fnTap = fnTap { CGEvent.tapEnable(tap: fnTap, enable: true) }
        case .keyDown:
            if fnIsDown { cancelFnHold() }
        case .flagsChanged:
            // Core Graphics' secondary Fn flag corresponds to NSEvent.ModifierFlags.function.
            let pressed = event.flags.contains(.maskSecondaryFn)
            if pressed == fnIsDown {
                if pressed && event.getIntegerValueField(.keyboardEventKeycode) != kVK_Function {
                    cancelFnHold()
                }
                return
            }
            fnIsDown = pressed
            if pressed {
                guard state == .idle, event.flags.intersection(otherModifiers).isEmpty,
                      !otherKeyIsDown() else { return }
                let timer = Timer(timeInterval: 0.25, target: self, selector: #selector(beginFnRecording),
                                  userInfo: nil, repeats: false)
                fnHoldTimer = timer
                RunLoop.main.add(timer, forMode: .common)
            } else {
                clearFnTimer()
                if state == .recording { stopRecording() }
            }
        default:
            break
        }
    }

    private func otherKeyIsDown() -> Bool {
        // Check keys already held when Fn went down, including keys with no modifier flag.
        (CGKeyCode(0)...CGKeyCode(127)).contains { key in
            key != kVK_Function && key != kVK_CapsLock
                && CGEventSource.keyState(.combinedSessionState, key: key)
        }
    }

    @objc private func beginFnRecording() {
        fnHoldTimer = nil
        let flags = CGEventSource.flagsState(.combinedSessionState)
        guard fnIsDown, state == .idle, flags.contains(.maskSecondaryFn),
              flags.intersection(otherModifiers).isEmpty, !otherKeyIsDown() else { return }
        startRecording()
    }

    private func clearFnTimer() {
        fnHoldTimer?.invalidate()
        fnHoldTimer = nil
    }

    private func cancelFnHold() {
        clearFnTimer()
        guard state == .recording else { return }
        // EOF aborts the Python recorder and lets it clean up without transcribing.
        state = .cancelling
        try? stopInput?.close()
        stopInput = nil
        hidePanel()
        updateStatus()
    }

    @objc private func toggle() {
        switch state {
        case .idle: startRecording()
        case .recording: stopRecording()
        case .transcribing, .cancelling: break
        }
    }

    private func startRecording() {
        let child = Process()
        let input = Pipe()
        let output = Pipe()
        let errors = Pipe()
        child.executableURL = executable
        child.arguments = ["--offline", "--stop-on-stdin"]
        if streaming { child.arguments?.append("--stream") }
        child.standardInput = input
        child.standardOutput = output
        child.standardError = errors

        do {
            try child.run()
        } catch {
            showError("Could not start cohere-dictate: \(error.localizedDescription)")
            return
        }

        process = child
        stopInput = input.fileHandleForWriting
        state = .recording
        livePreview = ""
        updateStatus()
        if streaming {
            showPanel("Preparing the model…")
        } else {
            showRecordingPanel()
        }

        // Drain both pipes concurrently so either stream can exceed the pipe buffer.
        Task {
            async let stdout = drain(output.fileHandleForReading)
            async let stderr = readDiagnostics(errors.fileHandleForReading)
            let (transcript, diagnostics) = await (stdout, stderr)
            await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
                DispatchQueue.global(qos: .userInitiated).async {
                    child.waitUntilExit()
                    continuation.resume()
                }
            }
            finishRecording(exitStatus: child.terminationStatus, stdout: transcript, stderr: diagnostics)
        }
    }

    private func showRecordingPanel() {
        showPanel("Recording…", detail: fnHold ? "Release Fn to stop" : "Press Ctrl+Option+Space to stop")
        NSSound(named: NSSound.Name("Tink"))?.play()
    }

    private func readDiagnostics(_ handle: FileHandle) async -> String? {
        let prefix = "[cohere-dictate:chunk] "
        var lastDiagnostic: String?
        do {
            for try await line in handle.bytes.lines {
                if streaming && line.hasPrefix(prefix) {
                    guard state == .recording || state == .transcribing else { continue }
                    livePreview = String(line.dropFirst(prefix.count).suffix(90))
                    detail.stringValue = livePreview
                    detail.isHidden = livePreview.isEmpty
                } else {
                    lastDiagnostic = line
                    if streaming && state == .recording
                        && line == "Recording. Press Enter to stop." {
                        showRecordingPanel()
                    }
                }
            }
        } catch {
            lastDiagnostic = error.localizedDescription
        }
        return lastDiagnostic
    }

    private func stopRecording() {
        guard let input = stopInput else { return }
        state = .transcribing
        updateStatus()
        showPanel("Transcribing…", detail: livePreview)
        try? input.write(contentsOf: Data([0x0A]))
        try? input.close()
        stopInput = nil
    }

    private func finishRecording(exitStatus: Int32, stdout: Data, stderr: String?) {
        let didRequestStop = state == .transcribing
        let wasCancelled = state == .cancelling
        try? stopInput?.close()
        stopInput = nil
        process = nil
        state = .idle
        updateStatus()
        if wasCancelled { return }

        guard exitStatus == 0 else {
            showError(stderr ?? "cohere-dictate exited with status \(exitStatus).")
            return
        }
        guard didRequestStop else {
            showError("cohere-dictate exited before recording stopped.")
            return
        }
        let transcript = String(decoding: stdout, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        guard !transcript.isEmpty else {
            showError("The transcript was empty.")
            return
        }

        let clipboard = NSPasteboard.general
        clipboard.clearContents()
        guard clipboard.setString(transcript, forType: .string) else {
            showError("Could not copy the transcript to the clipboard.")
            return
        }
        let preview = transcript.prefix(120).split(whereSeparator: \.isNewline).joined(separator: " ")
        showPanel("Copied to clipboard", detail: preview, seconds: 4)
        NSSound(named: NSSound.Name("Glass"))?.play()
    }

    private func updateStatus() {
        let symbol: String
        let title: String
        switch state {
        case .idle:
            symbol = "mic"
            title = "Idle"
            toggleItem.title = "Start Recording"
        case .recording:
            symbol = "record.circle.fill"
            title = "Recording…"
            toggleItem.title = "Stop Recording"
        case .transcribing:
            symbol = "waveform"
            title = "Transcribing…"
            toggleItem.title = title
        case .cancelling:
            symbol = "mic"
            title = "Cancelling recording…"
            toggleItem.title = title
        }
        toggleItem.isEnabled = state == .idle || state == .recording
        statusItem.button?.image = NSImage(systemSymbolName: symbol, accessibilityDescription: title)
        statusItem.button?.imagePosition = .imageLeading
        statusItem.button?.title = state == .idle ? "" : title
        let shortcut = fnHold ? "Hold Fn" : "Ctrl+Option+Space"
        statusItem.button?.toolTip = "cohere-dictate – \(title) (\(shortcut))"
    }

    private func configurePanel() {
        panel.titleVisibility = .hidden
        panel.titlebarAppearsTransparent = true
        panel.isFloatingPanel = true
        panel.hidesOnDeactivate = false
        panel.ignoresMouseEvents = true
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.level = .floating
        heading.font = .boldSystemFont(ofSize: 14)
        detail.font = .systemFont(ofSize: 12)
        detail.textColor = .secondaryLabelColor
        detail.maximumNumberOfLines = 2
        detail.lineBreakMode = .byTruncatingTail

        let stack = NSStackView(views: [heading, detail])
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 4
        stack.translatesAutoresizingMaskIntoConstraints = false
        let content = NSView()
        content.addSubview(stack)
        panel.contentView = content
        NSLayoutConstraint.activate([
            stack.leadingAnchor.constraint(equalTo: content.leadingAnchor, constant: 14),
            stack.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -14),
            stack.centerYAnchor.constraint(equalTo: content.centerYAnchor)
        ])
    }

    private func showError(_ message: String) {
        showPanel("Error", detail: message, seconds: 6)
    }

    private func showPanel(_ title: String, detail message: String = "", seconds: TimeInterval? = nil) {
        panelTimer?.invalidate()
        panelTimer = nil
        heading.stringValue = title
        detail.stringValue = message
        detail.isHidden = message.isEmpty
        let mouse = NSEvent.mouseLocation
        if let screen = NSScreen.screens.first(where: { $0.frame.contains(mouse) }) ?? NSScreen.main {
            let frame = screen.visibleFrame
            panel.setFrameTopLeftPoint(NSPoint(x: frame.maxX - panel.frame.width - 16, y: frame.maxY - 16))
        }
        panel.orderFrontRegardless()
        if let seconds = seconds {
            panelTimer = Timer.scheduledTimer(timeInterval: seconds, target: self,
                                              selector: #selector(hidePanel), userInfo: nil, repeats: false)
        }
    }

    @objc private func hidePanel() {
        panel.orderOut(nil)
        panelTimer = nil
    }
}

private func failStartup(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

var arguments = Array(CommandLine.arguments.dropFirst())
let usage = """
    Usage: cohere-dictate-hotkey [--fn-hold] [--stream] [path-to-cohere-dictate]
      Default    Press Ctrl+Option+Space to start or stop recording
      --fn-hold  Hold Fn / 🌐 to record and release it to stop
      --stream   Show finalized transcript segments in the panel while recording
    """
if arguments == ["--help"] || arguments == ["-h"] {
    print(usage)
    exit(0)
}
var fnHold = false
var streaming = false
while let option = arguments.first, option.hasPrefix("-") {
    switch option {
    case "--fn-hold" where !fnHold: fnHold = true
    case "--stream" where !streaming: streaming = true
    default: failStartup(usage)
    }
    arguments.removeFirst()
}
guard arguments.count <= 1 else { failStartup(usage) }
let executable = URL(fileURLWithPath: arguments.first ?? ".venv/bin/cohere-dictate")
guard FileManager.default.isExecutableFile(atPath: executable.path) else {
    failStartup("Cannot run cohere-dictate: \(executable.path)\n\(usage)")
}

// Writing the stop byte can race with the child exiting and closing its pipe.
signal(SIGPIPE, SIG_IGN)
MainActor.assumeIsolated {
    let app = NSApplication.shared
    app.setActivationPolicy(.accessory)
    let delegate = HotkeyApp(executable: executable, fnHold: fnHold, streaming: streaming)
    app.delegate = delegate
    withExtendedLifetime(delegate) { app.run() }
}
