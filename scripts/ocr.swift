import Foundation
import Vision

guard CommandLine.arguments.count == 2 else { exit(2) }

let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.recognitionLanguages = ["en-IN", "en-US"]
request.usesLanguageCorrection = false

do {
    let handler = VNImageRequestHandler(url: URL(fileURLWithPath: CommandLine.arguments[1]))
    try handler.perform([request])
    for observation in request.results ?? [] {
        if let result = observation.topCandidates(1).first { print(result.string) }
    }
} catch {
    FileHandle.standardError.write(Data("\(error)\n".utf8))
    exit(1)
}
