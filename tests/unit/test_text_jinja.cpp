// Chat-template interpreter tests (src/text/jinja*.cpp). Expected strings are transformers 5.20.2's render (jinja2
// 3.1.6 with HF's chat-template environment), generated once and hardcoded: no file access (these run on the iPhone).
// The full differential matrix against HF (10 model families) is tests/python/test_text_jinja.py.
#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <cstdio>
#include <string>

#include "lokinfer/text/jinja.h"

using namespace lk;
using namespace lk::text;

namespace {

constexpr int64_t kNow = 1721995200;  // 2024-07-26 12:00 UTC: the same local date in every time zone within +-11 h (strftime_now is local time, like Python datetime.now(); the iPhone ran in another zone than the Mac)

json::Value js(std::string_view s) {
  auto v = json::parse(s);
  REQUIRE(v.isOk());
  return v.take();
}
std::shared_ptr<const ChatTemplate> compile(std::string_view src) {
  auto t = ChatTemplate::parse(src);
  INFO(t.status().message());
  REQUIRE(t.isOk());
  return t.take();
}
Expected<std::string> renderSrc(std::string_view src, std::string_view messages = "[]", std::string_view kwargs = "{}",
                                bool agp = false) {
  auto t = ChatTemplate::parse(src);
  if (!t) return t.status();
  TemplateOptions o;
  o.addGenerationPrompt = agp;
  o.kwargs = js(kwargs);
  o.nowUnixSeconds = kNow;
  return (*t)->renderText(js(messages), o);
}

struct EngineCase {
  const char* src;
  const char* want;  // nullptr: an error
  const char* error;  // raise_exception message (exact), "" = any error
};
const EngineCase kEngine[] = {
    {"{{ 1 + 2 }}|{{ 7 // -2 }}|{{ -7 % 3 }}|{{ 1 / 2 }}|{{ 4 / 2 }}|{{ 2 ** 10 }}|{{ 2 ** -1 }}|{{ 1e16 }}|{{ 0.1 + 0.2 }}",
     "3|-4|2|0.5|2.0|1024|0.5|1e+16|0.30000000000000004", nullptr},
    {"{{ [1, 'a', none, true, 1.5, (1,), {'k': [2]}] }}|{{ 'it\\'s' }}|{{ ['it\\'s', \"q\\\"x\"] }}|{{ (1, 2) }}",
     "[1, 'a', None, True, 1.5, (1,), {'k': [2]}]|it's|[\"it's\", 'q\"x']|(1, 2)", nullptr},
    {"{{ 'abc'[::-1] }}|{{ 'h\303\251llo'[1:3] }}|{{ [1,2,3,4][1:] }}|{{ [1,2,3][-1] }}|{{ 'abc'[5] is defined }}|{{ [1,2,3][::-2] }}",
     "cba|\303\251l|[2, 3, 4]|3|False|[3, 1]", nullptr},
    {"{{ x is defined }}|{{ x|length }}|{{ x|default('d') }}|{{ none|default('d') }}|{{ ''|default('d', true) }}|{{ x }}",
     "False|0|d|None|d|", nullptr},
    {"{% for a, b in {'x': 1, 'y': 2}|items %}{{ loop.index }}{{ a }}={{ b }}{{ ',' if not loop.last }}{% endfor %}",
     "1x=1,2y=2", nullptr},
    {"{% for i in range(5) if i is odd %}{{ i }}{{ loop.previtem is defined }}{% else %}none{% endfor %}",
     "1False3True", nullptr},
    {"{% for i in [] %}x{% else %}empty{% endfor %}|{% for i in range(3) %}{% if i == 1 %}{% continue %}{% endif %}{{ i }}{% endfor %}",
     "empty|02", nullptr},
    {"{% for i in range(9) %}{% if i == 3 %}{% break %}{% endif %}{{ i }}{% endfor %}",
     "012", nullptr},
    {"{% set ns = namespace(n=0, s='') %}{% for c in 'h\303\251llo' %}{% set ns.n = ns.n + 1 %}{% set ns.s = c + ns.s %}{% endfor %}{{ ns.n }}{{ ns.s }}",
     "5oll\303\251h", nullptr},
    {"{% macro f(a, b=2, c='x') %}{{ a }}{{ b }}{{ c }}{% endmacro %}{{ f(1) }}|{{ f(1, 3) }}|{{ f(1, c='y') }}",
     "12x|13x|12y", nullptr},
    {"{% macro fact(n) %}{% if n <= 1 %}1{% else %}{{ n * fact(n - 1)|int }}{% endif %}{% endmacro %}{{ fact(5) }}",
     "120", nullptr},
    {"{% set x %}  captured {{ 1 + 1 }}  {% endset %}[{{ x }}]{% set y | upper %}up{% endset %}{{ y }}",
     "[  captured 2  ]UP", nullptr},
    {"{{ ' a b  c '.split() }}|{{ 'a,b,,c'.split(',') }}|{{ 'a,b,c'.split(',', 1) }}|{{ 'a,b,c'.rsplit(',', 1) }}|{{ '  x '.strip() }}|{{ 'xxaxx'.strip('x') }}",
     "['a', 'b', 'c']|['a', 'b', '', 'c']|['a', 'b,c']|['a,b', 'c']|x|a", nullptr},
    {"{{ 'Hello World'.upper() }}{{ 'ABC'.lower() }}{{ 'hello world'.title() }}{{ 'hELLO'.capitalize() }}{{ 'a-b'.replace('-', '+') }}",
     "HELLO WORLDabcHello WorldHelloa+b", nullptr},
    {"{{ 'abc'.startswith('ab') }}{{ 'abc'.endswith(('x', 'c')) }}{{ 'abc'.find('c') }}{{ 'a{}b{}'.format(1, 'z') }}",
     "TrueTrue2a1bz", nullptr},
    {"{{ {'b': 1, 'a': 2}|dictsort }}|{{ [3, 1, 2]|sort }}|{{ ['b', 'A', 'c']|sort }}|{{ [1, 2, 3]|sum }}|{{ [1, 2]|first }}{{ [1, 2]|last }}",
     "[('a', 2), ('b', 1)]|[1, 2, 3]|['A', 'b', 'c']|6|12", nullptr},
    {"{{ ['a', 'b']|join(', ') }}|{{ ['a', 'b']|map('upper')|list }}|{{ [{'n': 1}, {'n': 2}]|map(attribute='n')|list }}",
     "a, b|['A', 'B']|[1, 2]", nullptr},
    {"{{ [1, 2, 3, 4]|select('even')|list }}|{{ [1, 2, 3]|reject('equalto', 2)|list }}|{{ [{'a': 1}, {'a': 0}]|selectattr('a')|list }}",
     "[2, 4]|[1, 3]|[{'a': 1}]", nullptr},
    {"{{ {'a': 'x', 'b': [1, 2.5, none, true], 'c': {'d': '\303\251<>&\\''}}|tojson }}",
     "{\"a\": \"x\", \"b\": [1, 2.5, null, true], \"c\": {\"d\": \"\303\251<>&'\"}}", nullptr},
    {"{{ {'a': 1, 'b': [1, 2]}|tojson(indent=2) }}|{{ {'b': 1, 'a': {'d': 1, 'c': 2}}|tojson(sort_keys=true) }}",
     "{\n  \"a\": 1,\n  \"b\": [\n    1,\n    2\n  ]\n}|{\"a\": {\"c\": 2, \"d\": 1}, \"b\": 1}", nullptr},
    {"{{ '\303\251\360\237\230\200\\n'|tojson(ensure_ascii=true) }}|{{ [1, 2]|tojson(separators=(',', ':')) }}|{{ {'a': []}|tojson(indent=0) }}",
     "\"\\u00e9\\ud83d\\ude00\\n\"|[1,2]|{\n\"a\": []\n}", nullptr},
    {"{{ '%s and %d'|format('x', 3) }}|{{ 'x' ~ 1 ~ none ~ true }}|{{ 'ab' * 3 }}|{{ [1] + [2] }}|{{ 'a' in 'cat' }}{{ 3 not in [1, 2] }}",
     "x and 3|x1NoneTrue|ababab|[1, 2]|TrueTrue", nullptr},
    {"{{ 1 < 2 < 3 }}{{ 3 > 2 > 2 }}{{ 1 == 1.0 }}{{ true == 1 }}{{ 'a' if false }}{{ 'b' if 0 else 'c' }}",
     "TrueFalseTrueTruec", nullptr},
    {"{{ 42|string|length }}{{ '42'|int + 1 }}{{ '4.5'|float }}{{ -3|abs }}{{ 3.14159|round(2) }}{{ 'x'|int }}",
     "2434.533.140", nullptr},
    {"{{ none is none }}{{ 1 is number }}{{ 1.0 is float }}{{ 'a' is string }}{{ {} is mapping }}{{ [] is sequence }}{{ 1 is divisibleby 3 }}",
     "TrueTrueTrueTrueTrueTrueFalse", nullptr},
    {"{% if true %}\n  yes\n{% endif %}\n  {% if false %}no{% endif %}\nend",
     "  yes\nend", nullptr},
    {"  {%- if true -%}  \nhello\n  {%- endif -%}  \n",
     "hello", nullptr},
    {"    {% if true %}\n    hello\n    {% endif %}\n",
     "    hello\n", nullptr},
    {"a  {% if true %}b{% endif %}  c\n{# comment #}\nd {#- trimmed -#} e\n  {# lstripped #}\nf",
     "a  b  c\nde\nf", nullptr},
    {"{{- '  x  ' -}}   {{ 'y' }}\n{% raw %}{{ not rendered }}{% endraw %}\n{%+ if true %}kept{% endif %}",
     "  x  y\n{{ not rendered }}kept", nullptr},
    {"x\r\ny\rz\n\n",
     "x\ny\nz\n", nullptr},
    {"  {{ 'expr not lstripped' }}\n\t{% if true %}tab{% endif %}\n\343\200\200{% if true %}ideographic{% endif %}\n{% if true %}  \n{% endif %}x",
     "  expr not lstripped\ntabideographic  \nx", nullptr},
    {"a {% if true %} b {% endif %} c\n  {%- if true %}\n\n  d{% endif -%}\n\n  e {{- ' f ' -}} g {#- c -#}\n h",
     "a  b  c\n  de f gh", nullptr},
    {"{% for i in range(3) %}\n  {{ i }}\n{% endfor %}\n{%- for i in 'ab' -%}\n  [{{ i }}]\n{%- endfor %}",
     "  0\n  1\n  2\n[a][b]", nullptr},
    {"{% if true %}{# c #}\n  {% endif %}|{{ '{{' }}{{ '}}' }}|{{ {'a': {'b': 1}}['a']['b'] }}|{{ [[1]][0][0] }}",
     "|{{}}|1|1", nullptr},
    {"{{ loop.cycle is defined }}{% for x in 'abc' %}{{ loop.cycle('o', 'e') }}{{ loop.revindex }}{{ loop.nextitem }}{% endfor %}",
     nullptr, ""},
    {"{{ 'b' > 'a' }}{{ '\303\251' > 'z' }}{{ [1, 2] < [1, 3] }}{{ (1, 'a') == (1, 'a') }}{{ [1] == (1,) }}{{ {'a': 1} == {'a': 1.0} }}",
     "TrueTrueTrueTrueFalseTrue", nullptr},
    {"{% set a = [1, 2, 3] %}{% for x in a %}{% set a = 'shadow' %}{{ a }}{% endfor %}{{ a }}",
     "shadowshadowshadow[1, 2, 3]", nullptr},
    {"{% set d = {'k': 'v', 'get': 'key'} %}{{ d.k }}{{ d['k'] }}{{ d.get('k') }}{{ d.get('zz', 'def') }}{{ d.missing is defined }}{{ d['get'] }}",
     "vvvdefFalsekey", nullptr},
    {"{{ none.attr is defined }}{{ (none|string).upper() }}{{ [1,2,3]|length }}{{ {'a': 1}.items()|list }}{{ {'a': 1}.keys()|list }}",
     "FalseNONE3[('a', 1)]['a']", nullptr},
    {"{% filter upper %}shout {{ 'this' }}{% endfilter %}|{% with a = 1, b = 2 %}{{ a + b }}{% endwith %}",
     "SHOUT THIS|3", nullptr},
    {"{% generation %}gen {{ 1 }}{% endgeneration %}|{{ \"adjacent\" ' strings' }}|{{ 0x1F }}{{ 1_000 }}",
     "gen 1|adjacent strings|311000", nullptr},
    {"{{ 'line1\\nline2'|indent(2) }}|{{ 'a\\nb'|indent(2, true) }}|{{ 'they\\'re here'|title }}|{{ [1,2,3,4,5]|batch(2)|list }}",
     "line1\n  line2|  a\n  b|They're Here|[[1, 2], [3, 4], [5]]", nullptr},
    {"{{ [3, 1, 2]|max }}{{ [3, 1, 2]|min }}{{ ['a', 'A', 'b']|unique|list }}{{ [1, 2, 3]|reverse|list }}{{ 'abc'|reverse }}",
     "31['a', 'b'][3, 2, 1]cba", nullptr},
    {"{{ 1.0 }}{{ 1.5e-7 }}{{ 123456789012345678.0 }}{{ -0.0 }}{{ 2.5|int }}{{ 10 / 4 }}{{ 3 * 1.5 }}",
     "1.01.5e-071.2345678901234568e+17-0.022.54.5", nullptr},
    {"{{ loop is defined }}{% for x in [[1, 2], [3, 4]] %}{% for y in x %}{{ loop.index0 }}{{ y }}{{ loop.length }}{% endfor %}{{ loop.index }}{% endfor %}",
     "False01212210321422", nullptr},
    {"{{ 'abc' ~ '\303\251' | upper }}{{ ('Caf\303\251'|lower).startswith('caf') }}{{ 'a b'.split(' ')|length }}",
     "abc\303\211True2", nullptr},
    {"{{ raise_exception('boom: ' ~ 1) }}",
     nullptr, "boom: 1"},
    {"{{ x.y }}",
     nullptr, ""},
    {"{{ 1 + 'a' }}",
     nullptr, ""},
    {"{{ [].append(1) }}",
     nullptr, ""},
    {"{% for k, v in [[1, 2, 3]] %}{% endfor %}",
     nullptr, ""},
};

const char* k_llama31 = R"TPL({{- bos_token }}
{%- if custom_tools is defined %}
    {%- set tools = custom_tools %}
{%- endif %}
{%- if not tools_in_user_message is defined %}
    {%- set tools_in_user_message = true %}
{%- endif %}
{%- if not date_string is defined %}
    {%- set date_string = "26 Jul 2024" %}
{%- endif %}
{%- if not tools is defined %}
    {%- set tools = none %}
{%- endif %}

{#- This block extracts the system message, so we can slot it into the right place. #}
{%- if messages[0]['role'] == 'system' %}
    {%- set system_message = messages[0]['content']|trim %}
    {%- set messages = messages[1:] %}
{%- else %}
    {%- set system_message = "" %}
{%- endif %}

{#- System message + builtin tools #}
{{- "<|start_header_id|>system<|end_header_id|>\n\n" }}
{%- if builtin_tools is defined or tools is not none %}
    {{- "Environment: ipython\n" }}
{%- endif %}
{%- if builtin_tools is defined %}
    {{- "Tools: " + builtin_tools | reject('equalto', 'code_interpreter') | join(", ") + "\n\n"}}
{%- endif %}
{{- "Cutting Knowledge Date: December 2023\n" }}
{{- "Today Date: " + date_string + "\n\n" }}
{%- if tools is not none and not tools_in_user_message %}
    {{- "You have access to the following functions. To call a function, please respond with JSON for a function call." }}
    {{- 'Respond in the format {"name": function name, "parameters": dictionary of argument name and its value}.' }}
    {{- "Do not use variables.\n\n" }}
    {%- for t in tools %}
        {{- t | tojson(indent=4) }}
        {{- "\n\n" }}
    {%- endfor %}
{%- endif %}
{{- system_message }}
{{- "<|eot_id|>" }}

{#- Custom tools are passed in a user message with some extra guidance #}
{%- if tools_in_user_message and not tools is none %}
    {#- Extract the first user message so we can plug it in here #}
    {%- if messages | length != 0 %}
        {%- set first_user_message = messages[0]['content']|trim %}
        {%- set messages = messages[1:] %}
    {%- else %}
        {{- raise_exception("Cannot put tools in the first user message when there's no first user message!") }}
{%- endif %}
    {{- '<|start_header_id|>user<|end_header_id|>\n\n' -}}
    {{- "Given the following functions, please respond with a JSON for a function call " }}
    {{- "with its proper arguments that best answers the given prompt.\n\n" }}
    {{- 'Respond in the format {"name": function name, "parameters": dictionary of argument name and its value}.' }}
    {{- "Do not use variables.\n\n" }}
    {%- for t in tools %}
        {{- t | tojson(indent=4) }}
        {{- "\n\n" }}
    {%- endfor %}
    {{- first_user_message + "<|eot_id|>"}}
{%- endif %}

{%- for message in messages %}
    {%- if not (message.role == 'ipython' or message.role == 'tool' or 'tool_calls' in message) %}
        {{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n'+ message['content'] | trim + '<|eot_id|>' }}
    {%- elif 'tool_calls' in message %}
        {%- if not message.tool_calls|length == 1 %}
            {{- raise_exception("This model only supports single tool-calls at once!") }}
        {%- endif %}
        {%- set tool_call = message.tool_calls[0].function %}
        {%- if builtin_tools is defined and tool_call.name in builtin_tools %}
            {{- '<|start_header_id|>assistant<|end_header_id|>\n\n' -}}
            {{- "<|python_tag|>" + tool_call.name + ".call(" }}
            {%- for arg_name, arg_val in tool_call.arguments | items %}
                {{- arg_name + '="' + arg_val + '"' }}
                {%- if not loop.last %}
                    {{- ", " }}
                {%- endif %}
                {%- endfor %}
            {{- ")" }}
        {%- else  %}
            {{- '<|start_header_id|>assistant<|end_header_id|>\n\n' -}}
            {{- '{"name": "' + tool_call.name + '", ' }}
            {{- '"parameters": ' }}
            {{- tool_call.arguments | tojson }}
            {{- "}" }}
        {%- endif %}
        {%- if builtin_tools is defined %}
            {#- This means we're in ipython mode #}
            {{- "<|eom_id|>" }}
        {%- else %}
            {{- "<|eot_id|>" }}
        {%- endif %}
    {%- elif message.role == "tool" or message.role == "ipython" %}
        {{- "<|start_header_id|>ipython<|end_header_id|>\n\n" }}
        {%- if message.content is mapping or message.content is iterable %}
            {{- message.content | tojson }}
        {%- else %}
            {{- message.content }}
        {%- endif %}
        {{- "<|eot_id|>" }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|start_header_id|>assistant<|end_header_id|>\n\n' }}
{%- endif %}
)TPL";
const char* k_llama32 = R"TPL({{- bos_token }}
{%- if custom_tools is defined %}
    {%- set tools = custom_tools %}
{%- endif %}
{%- if not tools_in_user_message is defined %}
    {%- set tools_in_user_message = true %}
{%- endif %}
{%- if not date_string is defined %}
    {%- if strftime_now is defined %}
        {%- set date_string = strftime_now("%d %b %Y") %}
    {%- else %}
        {%- set date_string = "26 Jul 2024" %}
    {%- endif %}
{%- endif %}
{%- if not tools is defined %}
    {%- set tools = none %}
{%- endif %}

{#- This block extracts the system message, so we can slot it into the right place. #}
{%- if messages[0]['role'] == 'system' %}
    {%- set system_message = messages[0]['content']|trim %}
    {%- set messages = messages[1:] %}
{%- else %}
    {%- set system_message = "" %}
{%- endif %}

{#- System message #}
{{- "<|start_header_id|>system<|end_header_id|>\n\n" }}
{%- if tools is not none %}
    {{- "Environment: ipython\n" }}
{%- endif %}
{{- "Cutting Knowledge Date: December 2023\n" }}
{{- "Today Date: " + date_string + "\n\n" }}
{%- if tools is not none and not tools_in_user_message %}
    {{- "You have access to the following functions. To call a function, please respond with JSON for a function call." }}
    {{- 'Respond in the format {"name": function name, "parameters": dictionary of argument name and its value}.' }}
    {{- "Do not use variables.\n\n" }}
    {%- for t in tools %}
        {{- t | tojson(indent=4) }}
        {{- "\n\n" }}
    {%- endfor %}
{%- endif %}
{{- system_message }}
{{- "<|eot_id|>" }}

{#- Custom tools are passed in a user message with some extra guidance #}
{%- if tools_in_user_message and not tools is none %}
    {#- Extract the first user message so we can plug it in here #}
    {%- if messages | length != 0 %}
        {%- set first_user_message = messages[0]['content']|trim %}
        {%- set messages = messages[1:] %}
    {%- else %}
        {{- raise_exception("Cannot put tools in the first user message when there's no first user message!") }}
{%- endif %}
    {{- '<|start_header_id|>user<|end_header_id|>\n\n' -}}
    {{- "Given the following functions, please respond with a JSON for a function call " }}
    {{- "with its proper arguments that best answers the given prompt.\n\n" }}
    {{- 'Respond in the format {"name": function name, "parameters": dictionary of argument name and its value}.' }}
    {{- "Do not use variables.\n\n" }}
    {%- for t in tools %}
        {{- t | tojson(indent=4) }}
        {{- "\n\n" }}
    {%- endfor %}
    {{- first_user_message + "<|eot_id|>"}}
{%- endif %}

{%- for message in messages %}
    {%- if not (message.role == 'ipython' or message.role == 'tool' or 'tool_calls' in message) %}
        {{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n'+ message['content'] | trim + '<|eot_id|>' }}
    {%- elif 'tool_calls' in message %}
        {%- if not message.tool_calls|length == 1 %}
            {{- raise_exception("This model only supports single tool-calls at once!") }}
        {%- endif %}
        {%- set tool_call = message.tool_calls[0].function %}
        {{- '<|start_header_id|>assistant<|end_header_id|>\n\n' -}}
        {{- '{"name": "' + tool_call.name + '", ' }}
        {{- '"parameters": ' }}
        {{- tool_call.arguments | tojson }}
        {{- "}" }}
        {{- "<|eot_id|>" }}
    {%- elif message.role == "tool" or message.role == "ipython" %}
        {{- "<|start_header_id|>ipython<|end_header_id|>\n\n" }}
        {%- if message.content is mapping or message.content is iterable %}
            {{- message.content | tojson }}
        {%- else %}
            {{- message.content }}
        {%- endif %}
        {{- "<|eot_id|>" }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|start_header_id|>assistant<|end_header_id|>\n\n' }}
{%- endif %}
)TPL";

struct LlamaCase {
  const char* tpl;
  const char* messages;
  const char* kwargs;
  bool agp;
  const char* want;
};
const LlamaCase kLlama[] = {
    {k_llama31, "[{\"role\": \"user\", \"content\": \"Hi\"}]", "{}", true,
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
    {k_llama31, "[{\"role\": \"user\", \"content\": \"Hi\"}, {\"role\": \"assistant\", \"content\": \"Hello! How can I help\?\"}, {\"role\": \"user\", \"content\": \"Tell me a joke.\"}]", "{}", true,
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nHello! How can I help\?<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nTell me a joke.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
    {k_llama31, "[{\"role\": \"system\", \"content\": \"You are a helpful assistant.\"}, {\"role\": \"user\", \"content\": \"q1\"}, {\"role\": \"assistant\", \"content\": \"a1\"}, {\"role\": \"user\", \"content\": \"q2\"}, {\"role\": \"assistant\", \"content\": \"a2\"}, {\"role\": \"user\", \"content\": \"q3\"}, {\"role\": \"assistant\", \"content\": \"a3\"}, {\"role\": \"user\", \"content\": \"q4\"}, {\"role\": \"assistant\", \"content\": \"a4\"}, {\"role\": \"user\", \"content\": \"q5\"}]", "{}", true,
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\nYou are a helpful assistant.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nq1<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\na1<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nq2<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\na2<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nq3<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\na3<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nq4<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\na4<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nq5<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
    {k_llama31, "[{\"role\": \"system\", \"content\": \"  sys  \\n\"}, {\"role\": \"user\", \"content\": \"\\n  padded user \\t\\n\"}, {\"role\": \"assistant\", \"content\": \"  answer \\n\\n\"}, {\"role\": \"user\", \"content\": \" x \"}]", "{}", true,
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\nsys<|eot_id|><|start_header_id|>user<|end_header_id|>\n\npadded user<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nanswer<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nx<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
    {k_llama31, "[{\"role\": \"user\", \"content\": \"h\\u00e9llo w\\u00f6rld \\u2014 \\u4e16\\u754c \\ud83c\\udf89 \\u03a9\\u03bc\\u03ad\\u03b3\\u03b1\\u2028line\\u00a0nbsp\"}, {\"role\": \"assistant\", \"content\": \"\\u00e7a va \\u2713\"}, {\"role\": \"user\", \"content\": \"\\u041f\\u0440\\u0438\\u0432\\u0435\\u0442\"}]", "{}", true,
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nh\303\251llo w\303\266rld \342\200\224 \344\270\226\347\225\214 \360\237\216\211 \316\251\316\274\316\255\316\263\316\261\342\200\250line\302\240nbsp<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n\303\247a va \342\234\223<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n\320\237\321\200\320\270\320\262\320\265\321\202<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
    {k_llama31, "[{\"role\": \"user\", \"content\": \"quote: <|eot_id|> <|begin_of_text|> <|im_end|> <|im_start|> <think> </think> <|end|> <|start|> <turn|> <|turn> <|user|> <bos>\"}, {\"role\": \"assistant\", \"content\": \"echo <|eot_id|> <|begin_of_text|> <|im_end|> <|im_start|> <think> </think> <|end|> <|start|> <turn|> <|turn> <|user|> <bos>\"}, {\"role\": \"user\", \"content\": \"and </think> end\"}]", "{}", true,
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nquote: <|eot_id|> <|begin_of_text|> <|im_end|> <|im_start|> <think> </think> <|end|> <|start|> <turn|> <|turn> <|user|> <bos><|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\necho <|eot_id|> <|begin_of_text|> <|im_end|> <|im_start|> <think> </think> <|end|> <|start|> <turn|> <|turn> <|user|> <bos><|eot_id|><|start_header_id|>user<|end_header_id|>\n\nand </think> end<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
    {k_llama31, "[{\"role\": \"user\", \"content\": \"Hi\"}, {\"role\": \"assistant\", \"content\": \"Hello there.\"}]", "{}", true,
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nHello there.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
    {k_llama31, "[{\"role\": \"user\", \"content\": \"Weather in Paris\?\"}, {\"role\": \"assistant\", \"content\": \"\", \"tool_calls\": [{\"id\": \"call_1\", \"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 2}}}]}, {\"role\": \"tool\", \"tool_call_id\": \"call_1\", \"name\": \"get_weather\", \"content\": \"{\\\"temp\\\": 14, \\\"unit\\\": \\\"C\\\"}\"}]", "{}", true,
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nWeather in Paris\?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\", \"days\": 2}}<|eot_id|><|start_header_id|>ipython<|end_header_id|>\n\n\"{\\\"temp\\\": 14, \\\"unit\\\": \\\"C\\\"}\"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
    {k_llama31, "[{\"role\": \"user\", \"content\": \"Hi\"}, {\"role\": \"assistant\", \"content\": \"Hello\"}, {\"role\": \"system\", \"content\": \"New instructions.\"}, {\"role\": \"user\", \"content\": \"Go on\"}]", "{}", true,
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nHello<|eot_id|><|start_header_id|>system<|end_header_id|>\n\nNew instructions.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nGo on<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
    {k_llama31, "[{\"role\": \"user\", \"content\": \"\"}]", "{}", true,
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
    {k_llama31, "[{\"role\": \"user\", \"content\": \"Hi\"}]", "{\"date_string\": \"29 Nov 2026\"}", true,
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 29 Nov 2026\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
    {k_llama31, "[{\"role\": \"user\", \"content\": \"Hi\"}, {\"role\": \"assistant\", \"content\": \"Hello there.\"}]", "{}", false,
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nHello there.<|eot_id|>"},
    {k_llama31, "[{\"role\": \"user\", \"content\": \"Hi\"}, {\"role\": \"assistant\", \"content\": \"Hello! How can I help\?\"}, {\"role\": \"user\", \"content\": \"Tell me a joke.\"}]", "{\"tools\": [{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get the current weather in a city.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\", \"description\": \"The city, e.g. Paris\"}, \"unit\": {\"type\": \"string\", \"enum\": [\"celsius\", \"fahrenheit\"], \"description\": \"Temperature unit\"}, \"days\": {\"type\": \"integer\", \"description\": \"Forecast days\", \"default\": 1}, \"tags\": {\"type\": \"array\", \"items\": {\"type\": \"string\"}, \"description\": \"Tags\"}, \"precise\": {\"type\": \"boolean\", \"nullable\": true, \"description\": \"High precision\"}, \"ratio\": {\"type\": \"number\", \"description\": \"A float with \\\"quotes\\\" and \\u00e9\"}}, \"required\": [\"city\"]}}}]}", true,
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nEnvironment: ipython\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nGiven the following functions, please respond with a JSON for a function call with its proper arguments that best answers the given prompt.\n\nRespond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}.Do not use variables.\n\n{\n    \"type\": \"function\",\n    \"function\": {\n        \"name\": \"get_weather\",\n        \"description\": \"Get the current weather in a city.\",\n        \"parameters\": {\n            \"type\": \"object\",\n            \"properties\": {\n                \"city\": {\n                    \"type\": \"string\",\n                    \"description\": \"The city, e.g. Paris\"\n                },\n                \"unit\": {\n                    \"type\": \"string\",\n                    \"enum\": [\n                        \"celsius\",\n                        \"fahrenheit\"\n                    ],\n                    \"description\": \"Temperature unit\"\n                },\n                \"days\": {\n                    \"type\": \"integer\",\n                    \"description\": \"Forecast days\",\n                    \"default\": 1\n                },\n                \"tags\": {\n                    \"type\": \"array\",\n                    \"items\": {\n                        \"type\": \"string\"\n                    },\n                    \"description\": \"Tags\"\n                },\n                \"precise\": {\n                    \"type\": \"boolean\",\n                    \"nullable\": true,\n                    \"description\": \"High precision\"\n                },\n                \"ratio\": {\n                    \"type\": \"number\",\n                    \"description\": \"A float with \\\"quotes\\\" and \303\251\"\n                }\n            },\n            \"required\": [\n                \"city\"\n            ]\n        }\n    }\n}\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nHello! How can I help\?<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nTell me a joke.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
    {k_llama32, "[{\"role\": \"user\", \"content\": \"Hi\"}]", "{}", true,
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
    {k_llama32, "[{\"role\": \"user\", \"content\": \"Hi\"}, {\"role\": \"assistant\", \"content\": \"Hello! How can I help\?\"}, {\"role\": \"user\", \"content\": \"Tell me a joke.\"}]", "{}", true,
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nHello! How can I help\?<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nTell me a joke.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
    {k_llama32, "[{\"role\": \"system\", \"content\": \"You are a helpful assistant.\"}, {\"role\": \"user\", \"content\": \"q1\"}, {\"role\": \"assistant\", \"content\": \"a1\"}, {\"role\": \"user\", \"content\": \"q2\"}, {\"role\": \"assistant\", \"content\": \"a2\"}, {\"role\": \"user\", \"content\": \"q3\"}, {\"role\": \"assistant\", \"content\": \"a3\"}, {\"role\": \"user\", \"content\": \"q4\"}, {\"role\": \"assistant\", \"content\": \"a4\"}, {\"role\": \"user\", \"content\": \"q5\"}]", "{}", true,
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\nYou are a helpful assistant.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nq1<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\na1<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nq2<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\na2<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nq3<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\na3<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nq4<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\na4<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nq5<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
    {k_llama32, "[{\"role\": \"system\", \"content\": \"  sys  \\n\"}, {\"role\": \"user\", \"content\": \"\\n  padded user \\t\\n\"}, {\"role\": \"assistant\", \"content\": \"  answer \\n\\n\"}, {\"role\": \"user\", \"content\": \" x \"}]", "{}", true,
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\nsys<|eot_id|><|start_header_id|>user<|end_header_id|>\n\npadded user<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nanswer<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nx<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
    {k_llama32, "[{\"role\": \"user\", \"content\": \"h\\u00e9llo w\\u00f6rld \\u2014 \\u4e16\\u754c \\ud83c\\udf89 \\u03a9\\u03bc\\u03ad\\u03b3\\u03b1\\u2028line\\u00a0nbsp\"}, {\"role\": \"assistant\", \"content\": \"\\u00e7a va \\u2713\"}, {\"role\": \"user\", \"content\": \"\\u041f\\u0440\\u0438\\u0432\\u0435\\u0442\"}]", "{}", true,
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nh\303\251llo w\303\266rld \342\200\224 \344\270\226\347\225\214 \360\237\216\211 \316\251\316\274\316\255\316\263\316\261\342\200\250line\302\240nbsp<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n\303\247a va \342\234\223<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n\320\237\321\200\320\270\320\262\320\265\321\202<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
    {k_llama32, "[{\"role\": \"user\", \"content\": \"quote: <|eot_id|> <|begin_of_text|> <|im_end|> <|im_start|> <think> </think> <|end|> <|start|> <turn|> <|turn> <|user|> <bos>\"}, {\"role\": \"assistant\", \"content\": \"echo <|eot_id|> <|begin_of_text|> <|im_end|> <|im_start|> <think> </think> <|end|> <|start|> <turn|> <|turn> <|user|> <bos>\"}, {\"role\": \"user\", \"content\": \"and </think> end\"}]", "{}", true,
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nquote: <|eot_id|> <|begin_of_text|> <|im_end|> <|im_start|> <think> </think> <|end|> <|start|> <turn|> <|turn> <|user|> <bos><|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\necho <|eot_id|> <|begin_of_text|> <|im_end|> <|im_start|> <think> </think> <|end|> <|start|> <turn|> <|turn> <|user|> <bos><|eot_id|><|start_header_id|>user<|end_header_id|>\n\nand </think> end<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
    {k_llama32, "[{\"role\": \"user\", \"content\": \"Hi\"}, {\"role\": \"assistant\", \"content\": \"Hello there.\"}]", "{}", true,
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nHello there.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
    {k_llama32, "[{\"role\": \"user\", \"content\": \"Weather in Paris\?\"}, {\"role\": \"assistant\", \"content\": \"\", \"tool_calls\": [{\"id\": \"call_1\", \"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 2}}}]}, {\"role\": \"tool\", \"tool_call_id\": \"call_1\", \"name\": \"get_weather\", \"content\": \"{\\\"temp\\\": 14, \\\"unit\\\": \\\"C\\\"}\"}]", "{}", true,
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nWeather in Paris\?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\", \"days\": 2}}<|eot_id|><|start_header_id|>ipython<|end_header_id|>\n\n\"{\\\"temp\\\": 14, \\\"unit\\\": \\\"C\\\"}\"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
    {k_llama32, "[{\"role\": \"user\", \"content\": \"Hi\"}, {\"role\": \"assistant\", \"content\": \"Hello\"}, {\"role\": \"system\", \"content\": \"New instructions.\"}, {\"role\": \"user\", \"content\": \"Go on\"}]", "{}", true,
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nHello<|eot_id|><|start_header_id|>system<|end_header_id|>\n\nNew instructions.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nGo on<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
    {k_llama32, "[{\"role\": \"user\", \"content\": \"\"}]", "{}", true,
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
    {k_llama32, "[{\"role\": \"user\", \"content\": \"Hi\"}]", "{\"date_string\": \"29 Nov 2026\"}", true,
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 29 Nov 2026\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
    {k_llama32, "[{\"role\": \"user\", \"content\": \"Hi\"}, {\"role\": \"assistant\", \"content\": \"Hello there.\"}]", "{}", false,
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nHello there.<|eot_id|>"},
    {k_llama32, "[{\"role\": \"user\", \"content\": \"Hi\"}, {\"role\": \"assistant\", \"content\": \"Hello! How can I help\?\"}, {\"role\": \"user\", \"content\": \"Tell me a joke.\"}]", "{\"tools\": [{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get the current weather in a city.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\", \"description\": \"The city, e.g. Paris\"}, \"unit\": {\"type\": \"string\", \"enum\": [\"celsius\", \"fahrenheit\"], \"description\": \"Temperature unit\"}, \"days\": {\"type\": \"integer\", \"description\": \"Forecast days\", \"default\": 1}, \"tags\": {\"type\": \"array\", \"items\": {\"type\": \"string\"}, \"description\": \"Tags\"}, \"precise\": {\"type\": \"boolean\", \"nullable\": true, \"description\": \"High precision\"}, \"ratio\": {\"type\": \"number\", \"description\": \"A float with \\\"quotes\\\" and \\u00e9\"}}, \"required\": [\"city\"]}}}]}", true,
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nEnvironment: ipython\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nGiven the following functions, please respond with a JSON for a function call with its proper arguments that best answers the given prompt.\n\nRespond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}.Do not use variables.\n\n{\n    \"type\": \"function\",\n    \"function\": {\n        \"name\": \"get_weather\",\n        \"description\": \"Get the current weather in a city.\",\n        \"parameters\": {\n            \"type\": \"object\",\n            \"properties\": {\n                \"city\": {\n                    \"type\": \"string\",\n                    \"description\": \"The city, e.g. Paris\"\n                },\n                \"unit\": {\n                    \"type\": \"string\",\n                    \"enum\": [\n                        \"celsius\",\n                        \"fahrenheit\"\n                    ],\n                    \"description\": \"Temperature unit\"\n                },\n                \"days\": {\n                    \"type\": \"integer\",\n                    \"description\": \"Forecast days\",\n                    \"default\": 1\n                },\n                \"tags\": {\n                    \"type\": \"array\",\n                    \"items\": {\n                        \"type\": \"string\"\n                    },\n                    \"description\": \"Tags\"\n                },\n                \"precise\": {\n                    \"type\": \"boolean\",\n                    \"nullable\": true,\n                    \"description\": \"High precision\"\n                },\n                \"ratio\": {\n                    \"type\": \"number\",\n                    \"description\": \"A float with \\\"quotes\\\" and \303\251\"\n                }\n            },\n            \"required\": [\n                \"city\"\n            ]\n        }\n    }\n}\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nHello! How can I help\?<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nTell me a joke.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
};

}  // namespace

TEST_CASE("jinja: expressions, statements, filters and whitespace control match jinja2", "[text]") {
  for (const EngineCase& c : kEngine) {
    INFO(c.src);
    auto r = renderSrc(c.src);
    if (c.want) {
      INFO(r.status().message());
      REQUIRE(r.isOk());
      CHECK(*r == c.want);
    } else {
      REQUIRE_FALSE(r.isOk());
      if (c.error && *c.error) CHECK(r.status().message() == c.error);
    }
  }
}

TEST_CASE("jinja: Llama 3.1 / 3.2 templates render like transformers", "[text]") {
  for (const LlamaCase& c : kLlama) {
    INFO(c.messages << " kwargs " << c.kwargs << " agp " << c.agp);
    auto t = compile(c.tpl);
    TemplateOptions o;
    o.addGenerationPrompt = c.agp;
    o.kwargs = js(c.kwargs);
    o.bosToken = "<|begin_of_text|>";
    o.eosToken = "<|eot_id|>";
    o.nowUnixSeconds = kNow;
    auto r = t->renderText(js(c.messages), o);
    INFO(r.status().message());
    REQUIRE(r.isOk());
    CHECK(*r == c.want);
    auto segs = t->render(js(c.messages), o);
    REQUIRE(segs.isOk());
    std::string joined;
    for (const auto& s : *segs) joined += s.text;
    CHECK(joined == c.want);
  }
}

TEST_CASE("jinja: raise_exception and runtime errors", "[text]") {
  auto r = renderSrc("{% if messages|length == 0 %}{{ raise_exception('No messages provided.') }}{% endif %}");
  REQUIRE_FALSE(r.isOk());
  CHECK(r.status().message() == "No messages provided.");
  // other errors carry line:col
  r = renderSrc("line one\n{{ messages[0].content.x }}", R"([{"role": "user"}])");
  REQUIRE_FALSE(r.isOk());
  CHECK(r.status().message().rfind("2:", 0) == 0);
  r = renderSrc("{{ 1 + 'a' }}");
  CHECK_FALSE(r.isOk());
  r = renderSrc("{{ [1].append(2) }}");  // the immutable sandbox
  CHECK_FALSE(r.isOk());
  r = renderSrc("{% macro f(n) %}{{ f(n + 1) }}{% endmacro %}{{ f(0) }}");  // unbounded recursion is an error, not a crash
  CHECK_FALSE(r.isOk());
}

TEST_CASE("jinja: parse errors carry a position", "[text]") {
  for (const char* bad : {"{% if x %}", "{{ 1 + }}", "{% for %}", "{% unknown %}", "{{ 'unterminated }}",
                          "{% include 'x' %}", "{{ (1, 2 }}", "{# never closed"}) {
    INFO(bad);
    auto t = ChatTemplate::parse(bad);
    REQUIRE_FALSE(t.isOk());
    CHECK(t.status().message().find(':') != std::string::npos);
  }
}

TEST_CASE("jinja: segment tagging follows input marking", "[text]") {
  const char* src =
      "{% for m in messages %}<{{ m.role|upper }}>{{ m.content|trim }}|{{ m.content.split('X')[0] }}|"
      "{{ m.content[1:] }}|{{ (m.content ~ '!')|upper }}{% endfor %}{{ tools|tojson }}{{ extra }}";
  auto t = compile(src);
  TemplateOptions o;
  o.addGenerationPrompt = false;
  o.kwargs = js(R"({"tools": [{"k": "v\"q"}], "extra": "not input"})");
  auto segs = t->render(js(R"([{"role": "user", "content": " aXb "}])"), o);
  REQUIRE(segs.isOk());
  std::vector<std::pair<std::string, bool>> got;
  for (const auto& s : *segs) got.emplace_back(s.text, s.user);
  const std::vector<std::pair<std::string, bool>> want = {
      {"<", false},       {"USER", true},  {">", false},  {"aXb", true},     {"|", false},    {" a", true},
      {"|", false},       {"aXb ", true},  {"|", false},  {" AXB ", true},   {"![{\"k\": \"", false},
      {"v\\\"q", true}, {"\"}]not input", false}};
  CHECK(got == want);
  // split pieces are marked only when the whole source is input
  auto t2 = compile("{{ ('<' ~ messages[0].content).split('|')[1] }}");
  auto s2 = t2->render(js(R"([{"role": "user", "content": "a|b"}])"), o);
  REQUIRE(s2.isOk());
  REQUIRE(s2->size() == 1);
  CHECK((*s2)[0].text == "b");
  CHECK_FALSE((*s2)[0].user);
}

TEST_CASE("jinja: JSON insertion order, int vs float, strftime_now", "[text]") {
  auto r = renderSrc("{{ messages[0]|tojson }}|{{ messages[0].n }}|{{ messages[0].f }}",
                     R"([{"z": 1, "a": [1.0, 2.50, -0.0, 1e20], "n": 3, "f": 3.0}])");
  REQUIRE(r.isOk());
  CHECK(*r == "{\"z\": 1, \"a\": [1.0, 2.5, -0.0, 1e+20], \"n\": 3, \"f\": 3.0}|3|3.0");
  r = renderSrc("{{ strftime_now('%Y-%m-%d') }}");
  REQUIRE(r.isOk());
  CHECK(*r == "2024-07-26");
}

TEST_CASE("jinja: render timing", "[text]") {
  // One-turn Llama render and an 81-message conversation (budgets: well under 50 us / 1 ms on an M2 Max; the checks
  // here are 20x looser so a loaded CI machine or the iPhone does not flake).
  auto t = compile(k_llama32);
  TemplateOptions o;
  o.bosToken = "<|begin_of_text|>";
  o.nowUnixSeconds = kNow;
  const json::Value one = js(R"([{"role": "user", "content": "Hi"}])");
  std::string conv = R"([{"role": "system", "content": "You are a helpful assistant."})";
  for (int k = 0; k < 40; ++k)
    conv += R"(, {"role": "user", "content": "Question number )" + std::to_string(k) +
            R"( about something reasonably long, with a few words more."}, {"role": "assistant", "content": "An answer )" +
            std::to_string(k) + R"( that is also a sentence or two long. It has some detail in it."})";
  conv += "]";
  const json::Value many = js(conv);
  auto time = [&](const json::Value& msgs, int iters) {
    REQUIRE(t->renderText(msgs, o).isOk());
    const auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < iters; ++k) (void)t->renderText(msgs, o);
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
  };
  const double us1 = time(one, 2000), us81 = time(many, 200);
  std::printf("jinja render: Llama 3.2 one turn %.1f us, 81 messages %.1f us\n", us1, us81);
  CHECK(us1 < 1000);
  CHECK(us81 < 20000);
}
