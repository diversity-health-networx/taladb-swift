import Foundation
import XCTest

@testable import TalaDB

// An encoder that reaches every container kind, so the package's own JSON
// encoder is checked against what Foundation's JSONEncoder would accept.
private struct Nested: Encodable {
    enum Keys: String, CodingKey { case inner, list, nothing }
    enum InnerKeys: String, CodingKey { case a }

    func encode(to encoder: Encoder) throws {
        var root = encoder.container(keyedBy: Keys.self)
        var inner = root.nestedContainer(keyedBy: InnerKeys.self, forKey: .inner)
        try inner.encode(1, forKey: .a)
        var list = root.nestedUnkeyedContainer(forKey: .list)
        try list.encode("x")
        try list.encodeNil()
        var object = list.nestedContainer(keyedBy: InnerKeys.self)
        try object.encode(true, forKey: .a)
        var tail = list.nestedUnkeyedContainer()
        try tail.encode(2.0)
        try root.encodeNil(forKey: .nothing)
    }
}

private struct KeyedSuper: Encodable {
    enum Keys: String, CodingKey { case base }

    func encode(to encoder: Encoder) throws {
        var root = encoder.container(keyedBy: Keys.self)
        try "payload".encode(to: root.superEncoder())
        try 5.encode(to: root.superEncoder(forKey: .base))
    }
}

private struct UnkeyedSuper: Encodable {
    func encode(to encoder: Encoder) throws {
        var list = encoder.unkeyedContainer()
        try true.encode(to: list.superEncoder())
    }
}

/// Records what a value's encoder reports about itself.
private final class Seen: @unchecked Sendable {
    var paths: [[String]] = []
    var userInfoCounts: [Int] = []
}

private struct Probe: Encodable {
    let seen: Seen

    func encode(to encoder: Encoder) throws {
        var value = encoder.singleValueContainer()
        seen.paths.append(value.codingPath.map(\.stringValue))
        seen.userInfoCounts.append(encoder.userInfo.count)
        try value.encode(1)
    }
}

private struct ProbeHolder: Encodable {
    enum Keys: String, CodingKey { case x }
    let seen: Seen

    func encode(to encoder: Encoder) throws {
        var root = encoder.container(keyedBy: Keys.self)
        try root.encode(Probe(seen: seen), forKey: .x)
    }
}

private struct ProbeList: Encodable {
    let seen: Seen

    func encode(to encoder: Encoder) throws {
        var list = encoder.unkeyedContainer()
        try list.encode(Probe(seen: seen))
    }
}

final class JSONCodingTests: XCTestCase {
    func testEveryCaseSurvivesAFoundationRoundTrip() throws {
        let value: JSONValue = [
            "n": nil, "b": true, "i": 7, "d": 1.5, "s": "text", "a": [1, "two"], "o": ["k": false],
        ]
        let data = try JSONEncoder().encode(value)
        XCTAssertEqual(try JSONDecoder().decode(JSONValue.self, from: data), value)
    }

    func testAccessorsReturnNilForTheWrongCase() {
        let object: JSONValue = ["name": "x", "count": 3, "ratio": 0.5]
        XCTAssertEqual(object["name"]?.stringValue, "x")
        XCTAssertEqual(object["count"]?.intValue, 3)
        XCTAssertEqual(object["count"]?.doubleValue, 3, "an integer widens to a double")
        XCTAssertEqual(object["ratio"]?.doubleValue, 0.5)
        XCTAssertNil(object["ratio"]?.intValue, "a double is not narrowed to an integer")
        XCTAssertNil(object["count"]?.stringValue)
        XCTAssertNil(object["name"]?.intValue)
        XCTAssertNil(object["name"]?.doubleValue)
        XCTAssertNil(object["missing"])
        XCTAssertNil(JSONValue.array([1])["name"], "only an object has keys")
    }

    func testTheEncoderReachesEveryContainerKind() throws {
        XCTAssertEqual(
            try encodeEngineJSON(Nested()),
            #"{"inner":{"a":1},"list":["x",null,{"a":true},[2.0]],"nothing":null}"#)
    }

    func testSuperEncodersLandUnderTheirOwnKeys() throws {
        XCTAssertEqual(try encodeEngineJSON(KeyedSuper()), #"{"base":5,"super":"payload"}"#)
        XCTAssertEqual(try encodeEngineJSON(UnkeyedSuper()), "[true]")
    }

    func testAnEncoderReportsItsPathAndNoUserInfo() throws {
        let seen = Seen()
        _ = try encodeEngineJSON(ProbeHolder(seen: seen))
        _ = try encodeEngineJSON(ProbeList(seen: seen))
        XCTAssertEqual(seen.paths, [["x"], ["Index 0"]])
        XCTAssertEqual(seen.userInfoCounts, [0, 0])
    }

    func testAnIncompatibleEngineNamesBothVersions() {
        let message = TalaDBError.incompatibleEngine(header: 2, library: 3).description
        XCTAssertTrue(message.contains("C ABI version 3"), message)
        XCTAssertTrue(message.contains("built for 2"), message)
    }
}

private func isInvalidArgument(_ error: Error) -> Bool {
    if case TalaDBError.invalidArgument = error { return true }
    return false
}

final class VectorArgumentAndMaintenanceTests: DatabaseTestCase {
    private var db: TalaDB!
    private var docs: TalaCollection<Doc>!

    override func setUp() async throws {
        try setUpWithError()
        db = try await TalaDB.open(at: file("maintenance.db"))
        docs = db.collection("docs", as: Doc.self)
        try await docs.createVectorIndex("embedding", dimensions: 2)
        try await docs.insertMany(
            (0..<12).map { i in
                let angle = Double(i) * .pi / 6
                return Doc(title: "d\(i)", embedding: [Float(cos(angle)), Float(sin(angle))])
            })
    }

    override func tearDown() async throws {
        db.close()
        try tearDownWithError()
    }

    func testRecallRefusesAnEmptyOrOversizedQuerySet() async {
        await assertThrowsAsync(
            try await docs.measureVectorRecall("embedding", queries: [], topK: 1), isInvalidArgument)
        let tooMany = [[Float]](repeating: [1, 0], count: 1001)
        await assertThrowsAsync(
            try await docs.measureVectorRecall("embedding", queries: tooMany, topK: 1), isInvalidArgument)
    }

    func testAVectorMustBeNonEmptyAndFinite() async {
        for bad: [Float] in [[], [.nan, 0], [.infinity, 0], [0, -.infinity]] {
            await assertThrowsAsync(
                try await docs.searchVectors("embedding", vector: bad, topK: 1), isInvalidArgument)
            await assertThrowsAsync(
                try await docs.measureVectorRecall("embedding", queries: [bad], topK: 1), isInvalidArgument)
        }
    }

    func testARebuildWithoutAProgressCallbackStillFinishes() async throws {
        let done = try await docs.rebuildVectorIndex("embedding", options: HnswOptions(m: 8, efConstruction: 32))
        XCTAssertEqual(done.state, .ready)
        XCTAssertEqual(done.processed, 12)
        let status = try await docs.vectorIndexStatus("embedding")
        XCTAssertEqual(status.state, .ready)
    }

    func testUpgradingAReadyIndexLeavesItSearchable() async throws {
        try await docs.rebuildVectorIndex("embedding", options: HnswOptions(m: 8, efConstruction: 32))
        try await docs.upgradeVectorIndex("embedding")
        let status = try await docs.vectorIndexStatus("embedding")
        XCTAssertEqual(status.state, .ready)
        let hit = try await docs.searchVectors("embedding", vector: [1, 0], topK: 1)
        XCTAssertEqual(hit.hits.first?.document.title, "d0")
    }

    func testDroppingAnIndexRemovesIt() async throws {
        try await docs.dropVectorIndex("embedding")
        await assertThrowsAsync(
            try await docs.searchVectors("embedding", vector: [1, 0], topK: 1), isEngineError)
    }

    func testDatabaseMaintenanceKeepsTheDocumentsAndTheIndex() async throws {
        try await docs.rebuildVectorIndex("embedding", options: HnswOptions(m: 8, efConstruction: 32))
        let removed = try await docs.deleteMany(["title": ["$in": ["d3", "d4", "d5"]]])
        XCTAssertEqual(removed, 3)

        try await db.compact()
        try await db.rebuildVectorIndexes()

        let remaining = try await docs.count()
        XCTAssertEqual(remaining, 9)
        let status = try await docs.vectorIndexStatus("embedding")
        XCTAssertEqual(status.state, .ready)
        let hit = try await docs.searchVectors("embedding", vector: [1, 0], topK: 1)
        XCTAssertEqual(hit.hits.first?.document.title, "d0")
    }
}
