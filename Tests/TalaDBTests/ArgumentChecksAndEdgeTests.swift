import Foundation
import XCTest

@testable import TalaDB

private func isInvalidArgument(_ error: Error) -> Bool {
    if case TalaDBError.invalidArgument = error { return true }
    return false
}

private struct EncodesNothing: Encodable {
    func encode(to encoder: Encoder) throws {}
}

final class JSONEdgeCaseTests: XCTestCase {
    func testALaterDuplicateKeyInADictionaryLiteralWins() {
        let value = JSONValue(dictionaryLiteral: ("a", 1), ("a", 2), ("b", 3))
        XCTAssertEqual(value, .object(["a": .int(2), "b": .int(3)]))
    }

    func testAnIntegerBeyondInt64IsSentAsADouble() throws {
        XCTAssertEqual(try encodeEngineJSON(UInt64.max), "1.8446744073709552e+19")
        XCTAssertEqual(try encodeEngineJSON(Int64.max), "9223372036854775807")
    }

    func testAValueThatEncodesNothingIsRejected() {
        XCTAssertThrowsError(try encodeEngineJSON(EncodesNothing())) { error in
            XCTAssertTrue(error is EncodingError, "\(error)")
        }
    }

    func testMalformedEngineJSONIsADecodingError() {
        let tooDeep = String(repeating: "[", count: 130) + String(repeating: "]", count: 130)
        let cases = [
            "",  // nothing at all
            "[1,",  // a value is missing after the comma
            "{\"a\" 1}",  // no colon after the key
            "\"ab\\",  // a string that ends inside an escape
            "\"unterminated",
            "tru",  // a literal cut short
            "nul",
            "1 2",  // trailing content
            tooDeep,  // deeper than the scanner allows
        ]
        for text in cases {
            let label = String(text.prefix(20))
            XCTAssertThrowsError(try decodeJSON(JSONValue.self, from: text), "should reject \(label)") { error in
                guard case TalaDBError.decoding = error else { return XCTFail("wrong error for \(label): \(error)") }
            }
        }
    }

    func testTheDepthLimitAllowsRealisticNesting() throws {
        let deep = String(repeating: "[", count: 100) + "1" + String(repeating: "]", count: 100)
        XCTAssertNoThrow(try decodeJSON(JSONValue.self, from: deep))
    }

    func testEveryErrorHasAReadableDescription() {
        XCTAssertEqual(TalaDBError.closed.description, "TalaDB database is closed")
        XCTAssertEqual(TalaDBError.invalidArgument("bad input").description, "bad input")
        XCTAssertEqual(
            TalaDBError.decoding("missing key").description, "TalaDB result could not be decoded: missing key")
        XCTAssertEqual(TalaDBError.engine("boom").description, "boom")
        XCTAssertNil(TalaDBError.closed.code)
        XCTAssertEqual(TalaDBError.engine("boom", code: "storage").code, "storage")
    }

    func testAConfigNeverPrintsItsPassphrase() {
        XCTAssertEqual(
            TalaDBConfig().description, "TalaDBConfig(passphrase: nil, flushEveryWrite: true)")
        let secret = TalaDBConfig(passphrase: "hunter2", flushEveryWrite: false).description
        XCTAssertEqual(secret, "TalaDBConfig(passphrase: <redacted>, flushEveryWrite: false)")
        XCTAssertFalse(secret.contains("hunter2"))
    }
}

final class ArgumentChecksAndEdgeTests: DatabaseTestCase {
    private var db: TalaDB!
    private var docs: TalaCollection<Doc>!

    override func setUp() async throws {
        try setUpWithError()
        db = try await TalaDB.open(at: file("edges.db"))
        docs = db.collection("docs", as: Doc.self)
        try await docs.createVectorIndex("embedding", dimensions: 2)
        try await docs.insertMany(
            (0..<20).map { i in
                let angle = Double(i) * .pi / 10
                return Doc(
                    title: "d\(i)", kind: i % 2 == 0 ? "a" : "b", embedding: [Float(cos(angle)), Float(sin(angle))])
            })
    }

    override func tearDown() async throws {
        db.close()
        try tearDownWithError()
    }

    func testAVectorIndexNeedsPositiveDimensions() async {
        await assertThrowsAsync(try await docs.createVectorIndex("other", dimensions: 0), isInvalidArgument)
        await assertThrowsAsync(try await docs.createVectorIndex("other", dimensions: -3), isInvalidArgument)
    }

    func testAVectorIndexCanBeCreatedWithAGraphFromTheStart() async throws {
        let other = db.collection("with-graph", as: Doc.self)
        try await other.createVectorIndex(
            "embedding", dimensions: 2, hnsw: HnswOptions(m: 8, efConstruction: 32))
        _ = try await other.insert(Doc(title: "only", embedding: [1, 0]))
        let status = try await other.vectorIndexStatus("embedding")
        XCTAssertEqual(status.options, HnswOptions(m: 8, efConstruction: 32))
    }

    func testEverySearchRefusesANegativeTopK() async {
        await assertThrowsAsync(
            try await docs.searchVectors("embedding", vector: [1, 0], topK: -1), isInvalidArgument)
        await assertThrowsAsync(
            try await docs.findNearest("embedding", vector: [1, 0], topK: -1), isInvalidArgument)
        await assertThrowsAsync(
            try await docs.searchText("title", query: "d1", topK: -1), isInvalidArgument)
        await assertThrowsAsync(
            try await docs.hybridSearch(
                textField: "title", text: "d1", vectorField: "embedding", vector: [1, 0], topK: -1),
            isInvalidArgument)
        await assertThrowsAsync(
            try await docs.hybridSearch(
                textField: "title", text: "d1", vectorField: "embedding", vector: [1, 0], topK: 1,
                options: HybridOptions(candidates: -1)),
            isInvalidArgument)
    }

    func testFindNearestHonoursAFilter() async throws {
        let hits = try await docs.findNearest("embedding", vector: [1, 0], topK: 5, filter: ["kind": "b"])
        XCTAssertFalse(hits.isEmpty)
        XCTAssertTrue(hits.allSatisfy { $0.document.kind == "b" }, "\(hits.map(\.document.kind))")
    }

    func testRecallNeedsAPositiveTopKAndTakesAFilter() async throws {
        await assertThrowsAsync(
            try await docs.measureVectorRecall("embedding", queries: [[1, 0]], topK: 0), isInvalidArgument)
        // Recall compares the graph with exact search, so the graph must exist.
        try await docs.rebuildVectorIndex("embedding", options: HnswOptions(m: 8, efConstruction: 32))
        let recall = try await docs.measureVectorRecall(
            "embedding", queries: [[1, 0]], topK: 3, filter: ["kind": "a"])
        XCTAssertEqual(recall.queries, 1)
        XCTAssertEqual(recall.topK, 3)
    }

    func testBuildBatchSizesAreChecked() async throws {
        for size in [0, 1025, -1] {
            await assertThrowsAsync(
                try await docs.rebuildVectorIndex("embedding", batchSize: size), isInvalidArgument)
            await assertThrowsAsync(
                try await docs.stepVectorBuild("embedding", id: "none", batchSize: size), isInvalidArgument)
        }
    }

    func testGroupingKeepsTheBestHitsPerGroup() async throws {
        // The query points just past d0 towards d1, so no two documents tie.
        let grouped = try await docs.searchVectors(
            "embedding", vector: [1, 0.1], topK: 10,
            options: VectorQueryOptions(mode: .exact, groupBy: "kind", groupSize: 1))
        XCTAssertEqual(grouped.hits.map(\.document.kind), ["a", "b"], "every kind, once each")
        XCTAssertEqual(grouped.hits.map(\.document.title), ["d0", "d1"], "the best hit of each kind")
    }

    func testAnnTakesEfSearchAndOversampling() async throws {
        try await docs.rebuildVectorIndex("embedding", options: HnswOptions(m: 8, efConstruction: 32))
        let result = try await docs.searchVectors(
            "embedding", vector: [1, 0], topK: 1,
            options: VectorQueryOptions(mode: .ann, efSearch: 32, oversampling: 4))
        XCTAssertEqual(result.execution.path, "hnsw")
        XCTAssertEqual(result.hits.first?.document.title, "d0")
    }

    func testADatabaseThatIsDroppedWithoutClosingReleasesItsFile() async throws {
        let url = file("dropped.db")
        do {
            let temporary = try await TalaDB.open(at: url)
            let notes = temporary.collection("notes", as: Note.self)
            _ = try await notes.insert(Note(title: "kept"))
        }
        // The engine takes a lock on the file; reopening shows the deinit closed it.
        // The last reference can go on the database's own queue just after insert()
        // returns, so wait, up to a limit, for as long as the file is still locked.
        let deadline = DispatchTime.now() + .seconds(10)
        var opened: TalaDB?
        while opened == nil {
            do {
                opened = try await TalaDB.open(at: url)
            } catch let error as TalaDBError
                where error.code == TalaDBErrorCode.storage && error.description.contains("already open")
            {
                guard DispatchTime.now() < deadline else {
                    return XCTFail("the dropped database did not release its file within 10 s: \(error)")
                }
                try await Task.sleep(nanoseconds: 10_000_000)
            }
        }
        let reopened = try XCTUnwrap(opened)
        defer { reopened.close() }
        let count = try await reopened.collection("notes", as: Note.self).count()
        XCTAssertEqual(count, 1)
    }

    func testFlushOnAnOpenDatabaseSucceeds() async throws {
        let batched = try await TalaDB.open(at: file("batched.db"), config: TalaDBConfig(flushEveryWrite: false))
        defer { batched.close() }
        _ = try await batched.collection("notes", as: Note.self).insert(Note(title: "x"))
        try await batched.flush()
        try batched.closeChecked()
        try batched.closeChecked()
    }
}
