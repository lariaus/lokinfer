import Testing
@testable import VoiceDictationCore

struct TranscriptAssemblerTests {
	@Test func volatileReplacesVolatile() {
		var a = TranscriptAssembler()
		a.apply("hel", isFinal: false)
		a.apply("hello world", isFinal: false)
		#expect(a.text == "hello world")
		#expect(a.finalized == "")
	}

	@Test func finalAppendsAndClearsVolatile() {
		var a = TranscriptAssembler()
		a.apply("hello wor", isFinal: false)
		a.apply("Hello world.", isFinal: true)
		#expect(a.text == "Hello world.")
		a.apply("how are", isFinal: false)
		#expect(a.text == "Hello world. how are")
		a.apply("How are you?", isFinal: true)
		#expect(a.text == "Hello world. How are you?")
		#expect(a.volatile == "")
	}

	@Test func noSpaceBeforePunctuationAndWhitespaceCollapsed() {
		#expect(TranscriptAssembler.join("Hello", ", world") == "Hello, world")
		#expect(TranscriptAssembler.join("  Hello  there ", "  you ") == "Hello there you")
		#expect(TranscriptAssembler.join("", " x ") == "x")
		#expect(TranscriptAssembler.join("x", "") == "x")
	}
}
