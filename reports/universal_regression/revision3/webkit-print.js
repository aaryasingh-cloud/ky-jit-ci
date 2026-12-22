// The WebKit standalone driver uses d8 print's space-joined arguments.
// Capture the original sink and String before the test can replace them.
(function (sink, stringify) {
    globalThis.print = function () {
        var line = "";
        for (var i = 0; i < arguments.length; ++i) {
            if (i !== 0) line += " ";
            line += stringify(arguments[i]);
        }
        sink(line);
    };
})(print, String);
