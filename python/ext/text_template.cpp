// Python bindings of the chat-template interpreter: lokinfer._lokinfer.text.ChatTemplate (tests/python/test_text_jinja.py).
#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <stdexcept>

#include "lokinfer/text/jinja.h"

namespace nb = nanobind;
using namespace lk;

namespace {

template <typename T>
T takeOrThrow(Expected<T> e) {
  if (!e) throw std::runtime_error(e.status().message());
  return e.take();
}

text::TemplateOptions options(bool addGenerationPrompt, const std::string& kwargsJson, const std::string& bos,
                              const std::string& eos, int64_t now) {
  text::TemplateOptions o;
  o.addGenerationPrompt = addGenerationPrompt;
  if (!kwargsJson.empty()) o.kwargs = takeOrThrow(json::parse(kwargsJson));
  o.bosToken = bos;
  o.eosToken = eos;
  o.nowUnixSeconds = now;
  return o;
}

}  // namespace

void bindTextTemplate(nb::module_& m) {
  nb::class_<text::ChatTemplate>(m, "ChatTemplate")
      .def_static("parse", [](const std::string& src) {
        return std::const_pointer_cast<text::ChatTemplate>(takeOrThrow(text::ChatTemplate::parse(src)));
      })
      .def("render_text", [](const text::ChatTemplate& t, const std::string& messagesJson, bool addGenerationPrompt,
                             const std::string& kwargsJson, const std::string& bos, const std::string& eos, int64_t now) {
        const json::Value msgs = takeOrThrow(json::parse(messagesJson));
        return takeOrThrow(t.renderText(msgs, options(addGenerationPrompt, kwargsJson, bos, eos, now)));
      }, nb::arg("messages_json"), nb::arg("add_generation_prompt") = true, nb::arg("kwargs_json") = "",
         nb::arg("bos") = "", nb::arg("eos") = "", nb::arg("now") = 0)
      .def("render", [](const text::ChatTemplate& t, const std::string& messagesJson, bool addGenerationPrompt,
                        const std::string& kwargsJson, const std::string& bos, const std::string& eos, int64_t now) {
        const json::Value msgs = takeOrThrow(json::parse(messagesJson));
        std::vector<std::pair<std::string, bool>> out;
        for (auto& s : takeOrThrow(t.render(msgs, options(addGenerationPrompt, kwargsJson, bos, eos, now))))
          out.emplace_back(std::move(s.text), s.user);
        return out;
      }, nb::arg("messages_json"), nb::arg("add_generation_prompt") = true, nb::arg("kwargs_json") = "",
         nb::arg("bos") = "", nb::arg("eos") = "", nb::arg("now") = 0);
}
