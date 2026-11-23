#pragma once

namespace inference::base {
    class NonCopyable {
    public:
        NonCopyable(const NonCopyable&) = delete;
        NonCopyable& operator=(const NonCopyable&) = delete;

        NonCopyable() = default;
        NonCopyable(NonCopyable&&) = default;
        ~NonCopyable() = default;
        NonCopyable& operator=(NonCopyable&&) = default;
    };
}